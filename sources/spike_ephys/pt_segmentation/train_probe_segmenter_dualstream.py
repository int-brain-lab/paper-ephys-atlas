"""
DualStreamProbeSegmenter: separate PT(neurons) + RoPE-TXF(channels), bridged
by RoPE cross-attention on shared probe-frame depth (µm).

Neuron branch: existing NeuronSegmenter (feature_type=all, exclude_stlfp=True);
extract features at x1d (before the parent's cls head); project to D=128.
Channel branch: Linear(30 → D) + k× RoPETransformerEncoderLayer (TXF baseline
architecture from spike_ephys/localizer/end_to_end.py).
Cross-attn bridge: RoPECrossAttnBlock applied N times, Q=channels K=V=neurons,
RoPE on shared depth axis (µm). Fusion mode {add, concat} via CLI.
Two heads: cls_neur on neuron features (no cross-attn), cls_ch on channel
features after cross-attn.

Usage:
    python -m spike_ephys.pt_segmentation.train_probe_segmenter_dualstream \
        --npz_dir       /projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg \
        --cell_agg_dir  /projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates \
        --channels_pqt  /projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt \
        --features_pqt  /projects/bdeu/hyu12/data/ephys-atlas/2026_W09/raw_ephys_features_denoised.pqt \
        --split_dir     /projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24 \
        --out_dir       /work/hdd/beez/hyu12/probe_seg_runs/dualstream_001 \
        --use_soft_labels --metric ch_f1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from spike_ephys.pt_segmentation.dataset import (
    build_label_mapping_from_pqt,
    compute_channel_feature_stats,
)
from spike_ephys.pt_segmentation.model import (
    NeuronSegmenter,
    _gn,
    _standardize_loc,
    interpolation,
)
from spike_ephys.pt_segmentation.train import (
    cleanup_ddp,
    is_main,
    collate_single,
    intersection_and_union,
    soft_cross_entropy,
)
from spike_ephys.pt_segmentation.train_probe_segmenter import (
    CombinedDatasetWithChannels,
    compute_channel_class_weights,
    run_epoch_dual,
    setup_ddp,
    _default_feature_cols,
)
from spike_ephys.localizer.end_to_end import (
    RotaryPositionalEmbedding,
    RoPETransformerEncoderLayer,
    _apply_rope,
)


# ─────────────────────────────────────────────────────────────────────────────
# RoPE cross-attention (Q channels, K/V neurons, shared depth axis in µm)
# ─────────────────────────────────────────────────────────────────────────────

class RoPECrossAttention(nn.Module):
    """Cross-attention with separate Q/K-V projections and RoPE on both sides.

    q_pos and k_pos must share the same axis (here: probe-frame depth in µm).
    Optionally adds a Gaussian relative-depth bias on pre-softmax logits:
        b(Δd) = -(d_q - d_k)^2 / (2 * σ^2)
    so nearby (in physical depth) Q–K pairs get higher attention probability.
    σ = depth_bias_sigma_um; set 0 (or negative) to disable.
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1,
                 depth_bias_sigma_um: float = 0.0,
                 depth_bias_mode: str = "fixed",
                 sigma_init_um: tuple[float, ...] | None = None):
        super().__init__()
        assert d_model % n_heads == 0
        if depth_bias_mode not in ("fixed", "learnable_per_head"):
            raise ValueError(f"bad depth_bias_mode: {depth_bias_mode}")
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.kv_proj = nn.Linear(d_model, 2 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)
        self.rope = RotaryPositionalEmbedding(self.head_dim)
        self.depth_bias_mode = depth_bias_mode
        if depth_bias_mode == "fixed":
            # Stored as float; 0 ⇒ disabled.
            self.depth_bias_sigma_um = float(depth_bias_sigma_um)
        else:
            # Learnable per-head log-σ; init log-spaced across heads so they
            # start with diverse scales matching the multi-scale behavior we
            # observed in v3b (heads ranged ~260 µm to ~1100 µm in practice).
            if sigma_init_um is None:
                if n_heads == 1:
                    sigma_init_um = (500.0,)
                else:
                    sigma_init_um = tuple(
                        float(np.exp(x)) for x in np.linspace(
                            np.log(200.0), np.log(2000.0), n_heads
                        )
                    )
            assert len(sigma_init_um) == n_heads, "sigma_init_um must match n_heads"
            log_init = torch.log(torch.tensor(sigma_init_um, dtype=torch.float32))
            self.log_sigma_per_head = nn.Parameter(log_init)
            # depth_bias_sigma_um kept as a placeholder for compatibility
            self.depth_bias_sigma_um = 0.0
        # Last attention weights cached for visualization (detached).
        #   shape: (B, H, L_q, L_k). Reset every forward call.
        self.last_attn: torch.Tensor | None = None
        self.last_qpos: torch.Tensor | None = None
        self.last_kpos: torch.Tensor | None = None

    def forward(self, q: torch.Tensor, kv: torch.Tensor,
                q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
        """
        q:  (B, L_q, D)    kv:  (B, L_k, D)
        q_pos: (B, L_q)    k_pos: (B, L_k)   — depth in µm
        """
        B, L_q, D = q.shape
        L_k = kv.shape[1]
        Q = self.q_proj(q).reshape(B, L_q, self.n_heads, self.head_dim)
        KV = self.kv_proj(kv).reshape(B, L_k, 2, self.n_heads, self.head_dim)
        K, V = KV.unbind(dim=2)

        cos_q, sin_q = self.rope(q_pos)                 # (B, L_q, head_dim//2)
        cos_k, sin_k = self.rope(k_pos)
        cos_q = cos_q.unsqueeze(2); sin_q = sin_q.unsqueeze(2)
        cos_k = cos_k.unsqueeze(2); sin_k = sin_k.unsqueeze(2)
        Q = _apply_rope(Q, cos_q, sin_q)
        K = _apply_rope(K, cos_k, sin_k)

        Q, K, V = (t.transpose(1, 2) for t in (Q, K, V))   # (B, H, L, head_dim)
        attn = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # Optional Gaussian relative-depth bias on logits
        if self.depth_bias_mode == "learnable_per_head":
            # delta: (B, L_q, L_k); sigma: (H,); bias: (B, H, L_q, L_k)
            delta = q_pos.unsqueeze(-1) - k_pos.unsqueeze(-2)
            sigma = torch.exp(self.log_sigma_per_head)                # (H,)
            depth_bias = -(delta.unsqueeze(1) ** 2) / (2.0 * sigma.view(1, -1, 1, 1) ** 2)
            attn = attn + depth_bias
        elif self.depth_bias_sigma_um > 0:
            # Fixed σ — same scale across all heads, broadcast.
            delta = q_pos.unsqueeze(-1) - k_pos.unsqueeze(-2)
            sigma = self.depth_bias_sigma_um
            depth_bias = -(delta * delta) / (2.0 * sigma * sigma)
            attn = attn + depth_bias.unsqueeze(1)

        attn_soft = attn.softmax(dim=-1)
        # Cache softmaxed attn for viz (no dropout applied in eval mode).
        self.last_attn = attn_soft.detach()
        self.last_qpos = q_pos.detach()
        self.last_kpos = k_pos.detach()
        attn_soft = self.dropout(attn_soft)
        out = (attn_soft @ V).transpose(1, 2).reshape(B, L_q, D)
        return self.out_proj(out)


class RoPECrossAttnBlock(nn.Module):
    """Pre-norm cross-attention block with FFN. fusion ∈ {add, concat}."""
    def __init__(self, dim: int, n_heads: int = 4,
                 ffn_mult: int = 4, dropout: float = 0.1,
                 fusion: str = "add",
                 depth_bias_sigma_um: float = 0.0,
                 depth_bias_mode: str = "fixed",
                 sigma_init_um: tuple[float, ...] | None = None):
        super().__init__()
        if fusion not in ("add", "concat"):
            raise ValueError(f"fusion must be 'add' or 'concat'; got {fusion!r}")
        self.fusion = fusion
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = RoPECrossAttention(dim, n_heads, dropout,
                                       depth_bias_sigma_um=depth_bias_sigma_um,
                                       depth_bias_mode=depth_bias_mode,
                                       sigma_init_um=sigma_init_um)
        self.norm_ff = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
            nn.Dropout(dropout),
        )
        if fusion == "concat":
            self.fusion_proj = nn.Linear(2 * dim, dim)
            self.fusion_norm = nn.LayerNorm(dim)

    def forward(self, q: torch.Tensor, kv: torch.Tensor,
                q_pos: torch.Tensor, k_pos: torch.Tensor) -> torch.Tensor:
        """q, kv unbatched: (L_q, D), (L_k, D). Positions: (L_q,), (L_k,)."""
        q_b = q.unsqueeze(0); kv_b = kv.unsqueeze(0)
        qp = q_pos.unsqueeze(0); kp = k_pos.unsqueeze(0)
        attn_out = self.attn(self.norm_q(q_b), self.norm_kv(kv_b), qp, kp)
        if self.fusion == "add":
            x = q_b + attn_out
        else:
            x = self.fusion_norm(self.fusion_proj(torch.cat([q_b, attn_out], dim=-1)))
        x = x + self.ff(self.norm_ff(x))
        return x.squeeze(0)


# ─────────────────────────────────────────────────────────────────────────────
# DualStreamProbeSegmenter
# ─────────────────────────────────────────────────────────────────────────────

class DualStreamProbeSegmenter(nn.Module):
    def __init__(self,
                 n_classes: int | None = None,        # legacy: same dim for both heads
                 n_classes_neur: int | None = None,   # NEW: neuron head output dim
                 n_classes_ch: int | None = None,     # NEW: channel head output dim
                 n_channel_features: int = 30,
                 d_model: int = 128,
                 channel_layers: int = 4,
                 channel_heads: int = 4,
                 channel_dropout: float = 0.1,
                 cross_attn_layers: int = 1,
                 cross_attn_heads: int = 4,
                 cross_attn_dropout: float = 0.1,
                 cross_attn_ffn_mult: int = 4,
                 cross_attn_fusion: str = "add",
                 ca_depth_bias_sigma_um: float = 0.0,
                 ca_depth_bias_mode: str = "fixed",
                 neuron_detach_for_crossattn: bool = False,
                 decouple_neur_head: bool = False,
                 bidirectional_cross_attn: bool = False,
                 # NeuronSegmenter passthrough kwargs
                 feat_dim: int = 32,
                 use_target_loc: bool = False,
                 normalize_loc: bool = True,
                 planes: list | None = None,
                 nsamples: list | None = None,
                 share_planes: int = 8):
        super().__init__()
        # Resolve head dimensions: prefer the explicit per-head args.
        if n_classes_neur is None:
            n_classes_neur = n_classes
        if n_classes_ch is None:
            n_classes_ch = n_classes
        if n_classes_neur is None or n_classes_ch is None:
            raise ValueError("must provide n_classes OR (n_classes_neur and n_classes_ch)")
        self.n_classes_neur = int(n_classes_neur)
        self.n_classes_ch = int(n_classes_ch)
        # Neuron PT branch (wvf + ACG + stPC), no peak-channel feature
        self.neuron_branch = NeuronSegmenter(
            n_classes=self.n_classes_neur,   # dummy (we drop the cls head below)
            feat_dim=feat_dim,
            feature_type="all",
            exclude_stlfp=True,
            use_target_loc=use_target_loc,
            normalize_loc=normalize_loc,
            planes=planes,
            nsamples=nsamples,
            share_planes=share_planes,
        )
        # Drop the parent's unused classifier head
        self.neuron_branch.cls = None

        planes_ = planes or [32, 64, 128]
        self.d_model = int(d_model)
        self.neuron_detach_for_crossattn = bool(neuron_detach_for_crossattn)
        self.cross_attn_layers_n = int(cross_attn_layers)
        # When True, cls_neur reads the raw PT output (planes[0] dim) directly,
        # NOT the projected x_neur (d_model dim). This decouples the neuron head
        # from cross-attn pressure on `neur_to_d` — matches the run_048_arch
        # neuron-only head exactly. Channel branch still uses the projected
        # neuron features as KV.
        self.decouple_neur_head = bool(decouple_neur_head)

        # Neuron post-PT projection to interaction dim D
        self.neur_to_d = nn.Linear(planes_[0], self.d_model)

        # Channel branch: bare Linear(30 → D) then k RoPE transformer blocks
        self.channel_input_proj = nn.Linear(n_channel_features, self.d_model)
        self.channel_layers = nn.ModuleList([
            RoPETransformerEncoderLayer(
                self.d_model, channel_heads, self.d_model * 4, channel_dropout,
            )
            for _ in range(int(channel_layers))
        ])
        self.channel_norm = nn.LayerNorm(self.d_model)

        # Cross-attention bridge.
        # cross_blocks: Q=channels, KV=neurons (channels stream — updates x_ch).
        # cross_blocks_neur (only when bidirectional): Q=neurons, KV=channels
        # (neurons stream — updates x_neur, runs in PARALLEL from un-updated tokens).
        self.bidirectional_cross_attn = bool(bidirectional_cross_attn)
        self.cross_blocks = nn.ModuleList([
            RoPECrossAttnBlock(
                self.d_model, cross_attn_heads, cross_attn_ffn_mult,
                cross_attn_dropout, fusion=cross_attn_fusion,
                depth_bias_sigma_um=ca_depth_bias_sigma_um,
                depth_bias_mode=ca_depth_bias_mode,
            )
            for _ in range(self.cross_attn_layers_n)
        ])
        if self.bidirectional_cross_attn and self.cross_attn_layers_n > 0:
            self.cross_blocks_neur = nn.ModuleList([
                RoPECrossAttnBlock(
                    self.d_model, cross_attn_heads, cross_attn_ffn_mult,
                    cross_attn_dropout, fusion=cross_attn_fusion,
                    depth_bias_sigma_um=ca_depth_bias_sigma_um,
                    depth_bias_mode=ca_depth_bias_mode,
                )
                for _ in range(self.cross_attn_layers_n)
            ])
        else:
            self.cross_blocks_neur = None

        # Per-modality classification heads (each gets its own output dim)
        self.cls_neur = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(self.d_model, self.n_classes_neur),
        )
        self.cls_ch = nn.Sequential(
            nn.Linear(self.d_model, self.d_model),
            nn.LayerNorm(self.d_model), nn.GELU(), nn.Dropout(0.2),
            nn.Linear(self.d_model, self.n_classes_ch),
        )

    def _neuron_features(self,
                         p0: torch.Tensor, wvf: torch.Tensor,
                         acg: torch.Tensor, stpc: torch.Tensor,
                         target_loc: torch.Tensor | None) -> torch.Tensor:
        """Mirror NeuronSegmenter.forward 'all' path up to x1d (skip cls)."""
        nb = self.neuron_branch
        p0 = p0.float()
        wvf_f = nb._encode_wvf(wvf, None)
        acg_f = nb.acg_enc(acg.float())
        stpc_f = nb.stpc_enc(stpc.float())
        parts = [wvf_f, acg_f, stpc_f]
        if nb.use_target_loc:
            loc = _standardize_loc(target_loc.float()) if nb.normalize_loc else target_loc.float()
            parts.append(loc)
        x0 = nb.fusion(torch.cat(parts, dim=-1))
        # Encoder
        p1, x1 = nb._run_enc_stage(nb.enc1, p0, x0)
        p2, x2 = nb._run_enc_stage(nb.enc2, p1, x1)
        p3, x3 = nb._run_enc_stage(nb.enc3, p2, x2)
        # Decoder
        tu3 = nb.dec3[0]
        x3d = tu3(p3, x3)
        for blk in nb.dec3[1:]:
            x3d = blk(p3, x3d)
        tu2 = nb.dec2[0]
        x2_proj = tu2.linear2(x3d)
        x2d = interpolation(p3, p2, x2_proj) + tu2.linear1(x2)
        for blk in nb.dec2[1:]:
            x2d = blk(p2, x2d)
        tu1 = nb.dec1[0]
        x1_proj = tu1.linear2(x2d)
        x1d = interpolation(p2, p1, x1_proj) + tu1.linear1(x1)
        for blk in nb.dec1[1:]:
            x1d = blk(p1, x1d)
        return x1d   # (N_n, planes[0])

    def forward(self,
                p0: torch.Tensor,
                wvf: torch.Tensor,
                acg: torch.Tensor,
                stpc: torch.Tensor,
                channel_pos: torch.Tensor,
                channel_feats: torch.Tensor,
                target_loc: torch.Tensor | None = None,
                **_unused) -> tuple[torch.Tensor, torch.Tensor]:
        # Neuron features (project to interaction dim)
        x_neur_pt = self._neuron_features(p0, wvf, acg, stpc, target_loc)
        x_neur = self.neur_to_d(x_neur_pt)                # (N_n, D)

        # Channel TXF (RoPE on depth)
        ch_pos_um = channel_pos[:, 1].float() * 1000.0     # (N_c,) µm
        x_ch = self.channel_input_proj(channel_feats.float())
        x_ch_b = x_ch.unsqueeze(0)                          # (1, N_c, D)
        pos_b = ch_pos_um.unsqueeze(0)                      # (1, N_c)
        for layer in self.channel_layers:
            x_ch_b = layer(x_ch_b, pos_b)
        x_ch = self.channel_norm(x_ch_b).squeeze(0)         # (N_c, D)

        # Cross-attention bridge (RoPE shared µm axis).
        #   ch direction:   Q=channels, KV=neurons  → updates x_ch
        #   neur direction: Q=neurons,  KV=channels → updates x_neur  (bidir only)
        # In bidirectional mode both blocks read the UN-updated tokens (snapshots
        # captured before the ch loop) so order doesn't matter.
        if self.cross_attn_layers_n > 0:
            neur_pos = p0[:, 1].float() * 1000.0             # (N_n,)
            x_neur_snap = x_neur
            x_ch_snap = x_ch
            kv_for_ch = (x_neur_snap.detach()
                         if self.neuron_detach_for_crossattn else x_neur_snap)
            for blk in self.cross_blocks:
                x_ch = blk(x_ch, kv_for_ch, ch_pos_um, neur_pos)
            if self.cross_blocks_neur is not None:
                for blk in self.cross_blocks_neur:
                    x_neur = blk(x_neur, x_ch_snap, neur_pos, ch_pos_um)

        return self.cls_neur(x_neur), self.cls_ch(x_ch)


# ─────────────────────────────────────────────────────────────────────────────
# Main (mostly mirrors train_probe_segmenter.main, swapping the model)
# ─────────────────────────────────────────────────────────────────────────────

class CombinedDatasetDual(CombinedDatasetWithChannels):
    """Thin subclass that:
      - is constructed with `label2idx_ch` (12-class incl. void) — parent uses this
        for ALL of its labels (hard + soft + channel-soft).
      - stores `label2idx_neur` (11-class — same as label2idx_ch minus 'void') so
        train loop knows the void index when masking it from the neuron loss.
    Void neurons (~0.26% of clusters, atlas-edge artifacts) are NOT filtered out
    of the dataset (that would break NPZ row alignment). Instead the train loop
    treats them as `ignore_index=-100` for the neuron CE.
    """
    def __init__(self, *args,
                 label2idx_neur: dict[str, int],
                 label2idx_ch: dict[str, int],
                 **kwargs):
        # Parent dataset operates entirely in the 12-class channel space.
        kwargs["label2idx"] = label2idx_ch
        super().__init__(*args, **kwargs)
        self.label2idx_neur = dict(label2idx_neur)
        self.label2idx_ch = dict(label2idx_ch)
        # Void index in the 12-class space (where neuron labels live too); -1 if absent.
        self.void_idx = label2idx_ch.get("void", -1)


def run_epoch_dual_v2(model: nn.Module, loader: DataLoader,
                     neur_criterion, optimiser,
                     device: torch.device,
                     n_classes_neur: int, n_classes_ch: int,
                     rank: int = 0,
                     use_soft_labels: bool = False,
                     neur_class_weights: torch.Tensor | None = None,
                     ch_class_weights: torch.Tensor | None = None,
                     use_target_loc: bool = False,
                     channel_loss_weight: float = 1.0,
                     void_idx: int = -1) -> dict:
    """Like run_epoch_dual but supports different n_classes per head.

    Neuron labels arrive in the 12-class channel space; the few void neurons
    (label == void_idx) are masked out before computing the 11-class neuron loss
    and metrics.
    """
    is_train = optimiser is not None
    model.train() if is_train else model.eval()
    total_loss = 0.0; n_valid = 0
    inter_n = np.zeros(n_classes_neur); union_n = np.zeros(n_classes_neur)
    pred_n  = np.zeros(n_classes_neur); tgt_n   = np.zeros(n_classes_neur)
    inter_c = np.zeros(n_classes_ch);   union_c = np.zeros(n_classes_ch)
    pred_c  = np.zeros(n_classes_ch);   tgt_c   = np.zeros(n_classes_ch)
    n_skipped = 0
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            ch_pos, ch_feats, ch_soft = batch[-3], batch[-2], batch[-1]
            head = batch[:-3]
            p, wvf, acg, _stlfp, stpc, labels = head[:6]
            idx = 6
            soft_targets = None
            if use_soft_labels and len(head) > idx:
                soft_targets = head[idx]; idx += 1
            bregma = head[idx] if (use_target_loc and len(head) > idx) else None
            if p.shape[0] < 4:
                n_skipped += 1; continue
            p = p.to(device); labels = labels.to(device)
            wvf = wvf.to(device); acg = acg.to(device); stpc = stpc.to(device)
            if bregma is not None: bregma = bregma.to(device)
            ch_pos = ch_pos.to(device); ch_feats = ch_feats.to(device); ch_soft = ch_soft.to(device)
            if soft_targets is not None: soft_targets = soft_targets.to(device)
            try:
                neur_logits, ch_logits = model(
                    p, wvf=wvf, acg=acg, stpc=stpc,
                    channel_pos=ch_pos, channel_feats=ch_feats,
                    target_loc=bregma,
                )
                # Neuron labels are in the 12-class space; the neuron head
                # outputs only the first 11 (no void). Drop the void column
                # from soft targets and use ignore_index for hard labels.
                if soft_targets is not None:
                    # soft_targets: (N, n_classes_ch=12). Drop the void column.
                    soft_neur = soft_targets[..., :n_classes_neur]
                    neur_loss = soft_cross_entropy(neur_logits, soft_neur, neur_class_weights)
                else:
                    labels_neur = labels
                    if void_idx >= 0:
                        labels_neur = labels.clone()
                        labels_neur[labels == void_idx] = -100
                    neur_loss = neur_criterion(neur_logits, labels_neur)
                ch_loss = soft_cross_entropy(ch_logits, ch_soft, ch_class_weights)
                loss = neur_loss + channel_loss_weight * ch_loss
            except RuntimeError as e:
                n_skipped += 1
                if is_train: optimiser.zero_grad()
                if is_main(rank): print(f"  [skip] {e}")
                continue
            if is_train:
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()
            total_loss += loss.item(); n_valid += 1
            pred = neur_logits.argmax(-1).cpu().numpy()
            tgt  = labels.cpu().numpy()
            # Drop void-labeled neurons from metric accumulation (labels are
            # in the 12-class channel space but neuron preds are 0..10).
            if void_idx >= 0:
                m = tgt != void_idx
                pred = pred[m]; tgt = tgt[m]
            ii, uu, hh = intersection_and_union(pred, tgt, n_classes_neur)
            ph = np.histogram(pred.reshape(-1), bins=np.arange(n_classes_neur + 1))[0]
            inter_n += ii; union_n += uu; pred_n += ph; tgt_n += hh
            ch_pred = ch_logits.argmax(-1).cpu().numpy()
            ch_tgt  = ch_soft.argmax(-1).cpu().numpy()
            ii, uu, hh = intersection_and_union(ch_pred, ch_tgt, n_classes_ch)
            ph = np.histogram(ch_pred.reshape(-1), bins=np.arange(n_classes_ch + 1))[0]
            inter_c += ii; union_c += uu; pred_c += ph; tgt_c += hh

    if n_skipped and is_main(rank):
        print(f"  [skipped {n_skipped} batches]")
    if dist.is_initialized():
        stats = torch.tensor([total_loss, n_valid], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss, n_valid = stats.tolist()
        # Aggregate per-head separately (different n_classes)
        for arr in (inter_n, union_n, pred_n, tgt_n, inter_c, union_c, pred_c, tgt_c):
            t = torch.from_numpy(arr).to(device)
            dist.all_reduce(t, op=dist.ReduceOp.SUM)
            arr[...] = t.cpu().numpy()
    def _m(inter, union, pred, tgt):
        iou = inter / (union + 1e-8)
        miou = float(np.nanmean(iou[union > 0])) if (union > 0).any() else 0.0
        prec = inter / (pred + 1e-8)
        rec  = inter / (tgt + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        present = tgt > 0
        macro_f1 = float(np.mean(f1[present])) if present.any() else 0.0
        return miou, macro_f1
    nmi, nf1 = _m(inter_n, union_n, pred_n, tgt_n)
    cmi, cf1 = _m(inter_c, union_c, pred_c, tgt_c)
    return {"loss": total_loss / max(n_valid, 1),
            "neur_miou": nmi, "neur_f1": nf1,
            "ch_miou": cmi, "ch_f1": cf1}


def build_label_mapping_from_channels(channels_pqt: str,
                                      mapping: str = "Cosmos",
                                      drop_void_fluid: bool = True) -> dict[str, int]:
    """Build label2idx from channels.pqt `acronym` column (matches TXF baseline).

    Includes `void` (and `root`), drops `void_fluid` by default — same as
    spike_ephys.classifier.predictor._drop_non_brain_classes which yields 12
    Cosmos classes. Use this instead of build_label_mapping_from_pqt(good_clusters.pqt)
    so the channel head has a proper `void` class for out-of-brain electrodes.
    """
    import pandas as pd
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    df = pd.read_parquet(channels_pqt, columns=["acronym"])
    cosmos = br.acronym2acronym(df["acronym"].values.astype(str), mapping=mapping)
    s = set(cosmos.tolist())
    if drop_void_fluid:
        s.discard("void_fluid")
    s.discard("")
    return {lab: i for i, lab in enumerate(sorted(s))}


def parse_args():
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--npz_dir", required=True)
    p.add_argument("--cell_agg_dir", required=True)
    p.add_argument("--channels_pqt", required=True)
    p.add_argument("--features_pqt", required=True)
    p.add_argument("--split_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--feature_list", default=None)
    # Optim
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--lr", type=float, default=6.334e-4)
    p.add_argument("--wd", type=float, default=8.442e-4)
    p.add_argument("--warmup_epochs", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", default=None)
    # PT neuron branch (run_048_arch defaults)
    p.add_argument("--feat_dim", type=int, default=32)
    p.add_argument("--planes", default="48,96,192")
    p.add_argument("--nsample", default="8,16,16")
    p.add_argument("--share_planes", type=int, default=4)
    p.add_argument("--use_target_loc", action="store_true")
    p.add_argument("--normalize_loc", action="store_true")
    # Channel TXF
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--channel_layers", type=int, default=4)
    p.add_argument("--channel_heads", type=int, default=4)
    p.add_argument("--channel_dropout", type=float, default=0.1)
    # Cross-attention
    p.add_argument("--cross_attn_layers", type=int, default=1,
                   help="0 disables cross-attn (PT-neurons + TXF-channels, no bridge).")
    p.add_argument("--cross_attn_heads", type=int, default=4)
    p.add_argument("--cross_attn_dropout", type=float, default=0.1)
    p.add_argument("--cross_attn_ffn_mult", type=int, default=4)
    p.add_argument("--cross_attn_fusion", default="add", choices=["add", "concat"])
    p.add_argument("--ca_depth_bias_sigma_um", type=float, default=0.0,
                   help="Fixed-mode Gaussian relative-depth bias σ in µm. "
                        "Only used when --ca_depth_bias_mode fixed; 0 disables.")
    p.add_argument("--ca_depth_bias_mode", default="fixed",
                   choices=["fixed", "learnable_per_head"],
                   help="'fixed' uses --ca_depth_bias_sigma_um for all heads. "
                        "'learnable_per_head' learns a separate σ per attention head "
                        "(init log-spaced 200–2000 µm) — preserves multi-scale attention.")
    p.add_argument("--neuron_detach_for_crossattn", action="store_true")
    p.add_argument("--bidirectional_cross_attn", action="store_true",
                   help="Add a parallel neurons→channels cross-attn stack so the "
                        "neuron head reads cross-attn-updated features. Both "
                        "directions read un-updated tokens (no order dependence).")
    # Loss / metric
    p.add_argument("--channel_loss_weight", type=float, default=1.0)
    p.add_argument("--use_soft_labels", action="store_true")
    p.add_argument("--metric", default="ch_f1",
                   choices=["neur_miou", "neur_f1", "ch_miou", "ch_f1", "combined_miou"])
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--exclude_root", action="store_true")
    # Optuna sweep hook
    p.add_argument("--optuna_trial_state_file", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    rank, local_rank, world_size = setup_ddp()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # ── Label mapping ────────────────────────────────────────────────────────
    # IMPORTANT: source from channels.pqt (acronym column), NOT good_clusters.pqt.
    # The channel head needs a `void` class for out-of-brain electrodes — matching
    # the TXF classifier baseline (predictor.py). good_clusters.pqt only has
    # spike-sorted neurons (never in void), so it omits `void`. Using it gave
    # an 11-class space; the correct 12-class space (10 brain + root + void) is
    # built here from channels.pqt.
    # Channel label space (12 classes incl void) — from channels.pqt.
    # Neuron label space (11 classes, void dropped) — derived by removing void.
    label_ch_path = out_dir / "label2idx_ch.json"
    label_neur_path = out_dir / "label2idx_neur.json"
    cell_agg_dir = Path(args.cell_agg_dir)
    pqt_path = cell_agg_dir / "good_clusters.pqt"   # still used for neuron enumeration
    if label_ch_path.exists() and label_neur_path.exists():
        label2idx_ch = json.loads(label_ch_path.read_text())
        label2idx_neur = json.loads(label_neur_path.read_text())
        if is_main(rank):
            print(f"Loaded {len(label2idx_neur)}/{len(label2idx_ch)} (neur/ch) labels from cache")
    else:
        label2idx_ch = build_label_mapping_from_channels(
            args.channels_pqt, mapping="Cosmos", drop_void_fluid=True
        )
        label2idx_neur = {k: i for i, k in enumerate(
            sorted([k for k in label2idx_ch if k != "void"])
        )}
        if args.exclude_root:
            label2idx_ch = {k: i for i, k in enumerate(
                sorted([k for k in label2idx_ch if k != "root"]))}
            label2idx_neur = {k: i for i, k in enumerate(
                sorted([k for k in label2idx_neur if k != "root"]))}
        if is_main(rank):
            label_ch_path.write_text(json.dumps(label2idx_ch, indent=2))
            label_neur_path.write_text(json.dumps(label2idx_neur, indent=2))
            print(f"  neur classes ({len(label2idx_neur)}): {list(label2idx_neur.keys())}")
            print(f"  ch   classes ({len(label2idx_ch)}): {list(label2idx_ch.keys())}")
    n_classes_neur = len(label2idx_neur)
    n_classes_ch = len(label2idx_ch)

    # ── Atlas ────────────────────────────────────────────────────────────────
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    # ── Splits ───────────────────────────────────────────────────────────────
    import pandas as pd
    all_pids = pd.read_parquet(pqt_path, columns=["pid"])["pid"].unique().tolist()
    pid_set = set(all_pids)
    split_dir = Path(args.split_dir)
    def _load(name):
        return [p for p in (split_dir / f"{name}.txt").read_text().split() if p in pid_set]
    train_pids = _load("train"); val_pids = _load("val"); test_pids = _load("test")
    if is_main(rank):
        print(f"Split: {len(train_pids)} train / {len(val_pids)} val / {len(test_pids)} test")

    # ── Voltage-feature stats ───────────────────────────────────────────────
    feature_cols = (
        [c.strip() for c in args.feature_list.split(",")] if args.feature_list
        else _default_feature_cols()
    )
    stats_path = out_dir / "channel_feat_stats.npz"
    if stats_path.exists():
        d = np.load(stats_path, allow_pickle=False)
        if list(d["feature_cols"]) != list(feature_cols):
            raise ValueError("feature_cols mismatch with saved stats")
        feat_mean, feat_std = d["mean"], d["std"]
    else:
        if is_main(rank):
            print(f"Computing channel-feat stats on {len(train_pids)} train PIDs ...")
        feat_mean, feat_std = compute_channel_feature_stats(
            args.features_pqt, feature_cols, train_pids
        )
        if is_main(rank):
            np.savez(stats_path, mean=feat_mean, std=feat_std,
                     feature_cols=np.array(feature_cols))
        if dist.is_initialized():
            dist.barrier()

    # ── Datasets ─────────────────────────────────────────────────────────────
    stlfp_path = cell_agg_dir / "good_stlfp.npy"
    stpc_path = cell_agg_dir / "good_stpc.npy"
    common = dict(
        pqt_path=pqt_path, npz_dir=args.npz_dir,
        stlfp_path=stlfp_path, stpc_path=stpc_path,
        label2idx_neur=label2idx_neur,
        label2idx_ch=label2idx_ch,
        channels_pqt=args.channels_pqt if args.use_target_loc else None,
        features_pqt=args.features_pqt,
        feature_cols=feature_cols, feature_mean=feat_mean, feature_std=feat_std,
        channels_pqt_for_real=args.channels_pqt,
        return_bregma=args.use_target_loc,
    )
    train_ds = CombinedDatasetDual(augment=True,  pids=train_pids, **common)
    val_ds   = CombinedDatasetDual(augment=False, pids=val_pids,   **common)
    test_ds  = CombinedDatasetDual(augment=False, pids=test_pids,  **common)
    for ds in (train_ds, val_ds, test_ds):
        ds.ba = ba
        if args.use_soft_labels:
            ds.use_soft_labels = True

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None
    train_loader = DataLoader(train_ds, batch_size=1,
                              shuffle=(train_sampler is None), sampler=train_sampler,
                              collate_fn=collate_single, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, sampler=val_sampler,
                            collate_fn=collate_single, num_workers=4)

    # ── Class weights (separate per head) ───────────────────────────────────
    if is_main(rank):
        print("Computing class weights …")
    from iblatlas.regions import BrainRegions
    from spike_ephys.pt_segmentation.dataset import acronym_to_cosmos_idx
    _br = BrainRegions()
    # Neuron weights — over the 11-class neuron space (void already filtered).
    neur_counts = np.zeros(n_classes_neur, dtype=np.float64)
    for pid in train_pids:
        idxs = train_ds.pid_to_indices.get(pid)
        if idxs is None or len(idxs) == 0:
            continue
        acrs = train_ds.acronyms[idxs]
        if args.exclude_root:
            cosmos = _br.acronym2acronym(np.asarray(acrs).astype(str), mapping="Cosmos")
            acrs = np.asarray(acrs)[cosmos != "root"]
        labs = acronym_to_cosmos_idx(np.asarray(acrs), label2idx_neur, _br)
        for lab in labs:
            neur_counts[int(lab)] += 1
    total_n = max(1.0, neur_counts.sum())
    neur_w = total_n / (n_classes_neur * np.maximum(neur_counts, 1))
    neur_w = np.minimum(neur_w, 10.0); neur_w[neur_counts == 0] = 0.0
    neur_w_t = torch.from_numpy(neur_w).float().to(device)

    # Channel weights — over the 12-class channel space (with void).
    ch_w = compute_channel_class_weights(train_ds, train_pids, n_classes_ch)
    ch_w_t = torch.from_numpy(ch_w).float().to(device)

    if is_main(rank):
        idx2label_n = {v: k for k, v in label2idx_neur.items()}
        idx2label_c = {v: k for k, v in label2idx_ch.items()}
        print(f"  Neuron classes (n={n_classes_neur}):")
        for i in range(n_classes_neur):
            print(f"    {idx2label_n[i]:<12} count={int(neur_counts[i]):>10,}  w={neur_w[i]:>6.3f}")
        print(f"  Channel classes (n={n_classes_ch}):")
        for i in range(n_classes_ch):
            print(f"    {idx2label_c[i]:<12} w={ch_w[i]:>6.3f}")

    # ── Model ────────────────────────────────────────────────────────────────
    planes = [int(x) for x in args.planes.split(",")]
    nsamples = [int(x) for x in args.nsample.split(",")]
    model = DualStreamProbeSegmenter(
        n_classes_neur=n_classes_neur,
        n_classes_ch=n_classes_ch,
        n_channel_features=len(feature_cols),
        d_model=args.d_model,
        channel_layers=args.channel_layers,
        channel_heads=args.channel_heads,
        channel_dropout=args.channel_dropout,
        cross_attn_layers=args.cross_attn_layers,
        cross_attn_heads=args.cross_attn_heads,
        cross_attn_dropout=args.cross_attn_dropout,
        cross_attn_ffn_mult=args.cross_attn_ffn_mult,
        cross_attn_fusion=args.cross_attn_fusion,
        ca_depth_bias_sigma_um=args.ca_depth_bias_sigma_um,
        ca_depth_bias_mode=args.ca_depth_bias_mode,
        neuron_detach_for_crossattn=args.neuron_detach_for_crossattn,
        bidirectional_cross_attn=args.bidirectional_cross_attn,
        feat_dim=args.feat_dim,
        use_target_loc=args.use_target_loc,
        normalize_loc=args.normalize_loc,
        planes=planes,
        nsamples=nsamples,
        share_planes=args.share_planes,
    ).to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    if is_main(rank):
        raw = model.module if world_size > 1 else model
        print(f"Params: {sum(p.numel() for p in raw.parameters()):,}  GPUs={world_size}  "
              f"d_model={args.d_model}  cross_attn={args.cross_attn_layers}x  "
              f"fusion={args.cross_attn_fusion}  "
              f"bidir={args.bidirectional_cross_attn}")

    neur_criterion = nn.CrossEntropyLoss(weight=neur_w_t, label_smoothing=0.1)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warmup_epochs = max(0, int(args.warmup_epochs))
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimiser, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(1, args.epochs - warmup_epochs))
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimiser, [warmup, cos], milestones=[warmup_epochs])
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    start_epoch = 0; best_metric = -float("inf"); no_improve = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        raw = model.module if world_size > 1 else model
        raw.load_state_dict(ckpt["model"])
        optimiser.load_state_dict(ckpt["optimiser"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt.get("best_metric", -float("inf"))

    log_path = out_dir / "train_log.csv"
    log_file = None
    if is_main(rank):
        write_header = (not log_path.exists()) or log_path.stat().st_size == 0 or start_epoch == 0
        log_file = open(log_path, "a")
        if write_header:
            log_file.write(
                "epoch,train_loss,tr_neur_miou,tr_neur_f1,tr_ch_miou,tr_ch_f1,"
                "val_loss,va_neur_miou,va_neur_f1,va_ch_miou,va_ch_f1,lr\n"
            )

    void_idx = label2idx_ch.get("void", -1)
    kw = dict(
        use_soft_labels=args.use_soft_labels,
        neur_class_weights=neur_w_t,
        ch_class_weights=ch_w_t,
        use_target_loc=args.use_target_loc,
        channel_loss_weight=args.channel_loss_weight,
        void_idx=void_idx,
    )

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        tr = run_epoch_dual_v2(model, train_loader, neur_criterion, optimiser,
                               device, n_classes_neur, n_classes_ch, rank, **kw)
        va = run_epoch_dual_v2(model, val_loader, neur_criterion, None,
                               device, n_classes_neur, n_classes_ch, rank, **kw)
        scheduler.step()

        early_stop = False
        if is_main(rank):
            lr_now = scheduler.get_last_lr()[0]
            print(f"[{epoch+1:03d}/{args.epochs}]  "
                  f"tr L={tr['loss']:.4f} N-mIoU={tr['neur_miou']:.4f} N-F1={tr['neur_f1']:.4f} "
                  f"C-mIoU={tr['ch_miou']:.4f} C-F1={tr['ch_f1']:.4f}  |  "
                  f"va L={va['loss']:.4f} N-mIoU={va['neur_miou']:.4f} N-F1={va['neur_f1']:.4f} "
                  f"C-mIoU={va['ch_miou']:.4f} C-F1={va['ch_f1']:.4f}  lr={lr_now:.2e}")
            log_file.write(
                f"{epoch+1},{tr['loss']:.6f},{tr['neur_miou']:.6f},{tr['neur_f1']:.6f},"
                f"{tr['ch_miou']:.6f},{tr['ch_f1']:.6f},"
                f"{va['loss']:.6f},{va['neur_miou']:.6f},{va['neur_f1']:.6f},"
                f"{va['ch_miou']:.6f},{va['ch_f1']:.6f},{lr_now:.2e}\n"
            )
            log_file.flush()

            raw = model.module if world_size > 1 else model
            ckpt = {"epoch": epoch, "model": raw.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_metric": best_metric, "metric_name": args.metric}
            torch.save(ckpt, out_dir / "last_model.pth")
            cur = (0.5 * va["neur_miou"] + 0.5 * va["ch_miou"]
                   if args.metric == "combined_miou" else va[args.metric])
            improved = cur > best_metric
            if improved:
                best_metric = cur; ckpt["best_metric"] = best_metric
                torch.save(ckpt, out_dir / "best_model.pth")
                print(f"  ↑ New best {args.metric} = {best_metric:.4f}")
            no_improve = 0 if improved else no_improve + 1

            if args.optuna_trial_state_file:
                state_path = Path(args.optuna_trial_state_file)
                state_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
                payload = {
                    "epoch": epoch + 1,
                    "neur_miou": va["neur_miou"], "neur_f1": va["neur_f1"],
                    "ch_miou": va["ch_miou"], "ch_f1": va["ch_f1"],
                    "combined_miou": 0.5 * va["neur_miou"] + 0.5 * va["ch_miou"],
                    "val_loss": va["loss"],
                    "best_metric": best_metric, "metric_name": args.metric,
                    "no_improve": no_improve,
                }
                tmp_path.write_text(json.dumps(payload))
                tmp_path.replace(state_path)
                prune_path = state_path.with_suffix(state_path.suffix + ".prune")
                if prune_path.exists():
                    print(f"  [optuna] prune signal received, exiting with code 42")
                    if log_file is not None:
                        log_file.close()
                    sys.exit(42)

        early_stop = (args.patience > 0 and no_improve >= args.patience and is_main(rank))
        if dist.is_initialized():
            stop_t = torch.tensor([1 if early_stop else 0], dtype=torch.int, device=device)
            dist.broadcast(stop_t, src=0)
            early_stop = bool(stop_t.item())
        if early_stop:
            if is_main(rank):
                print(f"  [early-stop] no improvement on {args.metric} for {args.patience} epochs")
            break

    if log_file is not None:
        log_file.close()
    cleanup_ddp()

    # ── Test ─────────────────────────────────────────────────────────────────
    if is_main(rank):
        raw = model.module if world_size > 1 else model
        ckpt_best = out_dir / "best_model.pth"
        if ckpt_best.exists():
            raw.load_state_dict(torch.load(ckpt_best, map_location=device)["model"])
        test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                                 collate_fn=collate_single, num_workers=4)
        te = run_epoch_dual_v2(raw, test_loader, neur_criterion, None,
                               device, n_classes_neur, n_classes_ch, 0, **kw)
        print(f"[TEST] L={te['loss']:.4f} N-mIoU={te['neur_miou']:.4f} "
              f"N-F1={te['neur_f1']:.4f} C-mIoU={te['ch_miou']:.4f} "
              f"C-F1={te['ch_f1']:.4f}")
        (out_dir / "test_metrics.json").write_text(json.dumps(te, indent=2))


if __name__ == "__main__":
    main()
