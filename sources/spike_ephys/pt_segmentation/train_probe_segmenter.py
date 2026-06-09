"""
ProbeSegmenter: PT-Transformer on a *combined* point cloud of neurons + channels.

Neurons (one point per cluster): wvf (mean), 3D ACG, stPC — from
  wvf_3dacg NPZs + cell_aggregates/good_stpc.npy + good_clusters.pqt.
Channels (one point per electrode): 30 voltage features from
  raw_ephys_features_denoised.pqt (the IBL classifier's input set).

Both branches feed the same PT encoder/decoder. The shared head emits region
logits per point. Loss = CE(neur) + alpha * soft_CE(channel) with soft
channel targets queried from the atlas template at each channel's bregma.

Usage (single GPU):
    python -m spike_ephys.pt_segmentation.train_probe_segmenter \
        --npz_dir       /projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg \
        --cell_agg_dir  /projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates \
        --channels_pqt  /projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt \
        --features_pqt  /projects/bdeu/hyu12/data/ephys-atlas/2026_W09/raw_ephys_features_denoised.pqt \
        --split_dir     /projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24 \
        --out_dir       /work/hdd/beez/hyu12/probe_seg_runs/run_001

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 -m spike_ephys.pt_segmentation.train_probe_segmenter ...
"""
from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from spike_ephys.pt_segmentation.dataset import (
    CombinedDataset,
    build_label_mapping_from_pqt,
    bregma_to_soft_labels,
    load_channel_features,
    compute_channel_feature_stats,
    get_np1_geometry,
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


# ─────────────────────────────────────────────────────────────────────────────
# Voltage-feature encoder (mirrors classifier MLP in
# spike_ephys/localizer/end_to_end.py:19-39 but emits features, not logits)
# ─────────────────────────────────────────────────────────────────────────────

class VoltageChannelEncoder(nn.Module):
    def __init__(self, in_dim: int, out_dim: int,
                 hidden_dims: tuple[int, ...] = (512, 64),
                 dropout: float = 0.336,
                 use_batchnorm: bool = True):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GlobalChannelAttention(nn.Module):
    """Single transformer block (self-attn + FFN) applied to the *channel* tokens
    only, AFTER the PT decoder. Lets every channel attend to every other channel
    globally — the missing ingredient vs the TXF classifier baseline."""
    def __init__(self, dim: int, n_heads: int = 4,
                 ffn_mult: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * ffn_mult),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_mult, dim),
        )
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N_c, dim) — unbatched. Add a batch dim of 1 for nn.MultiheadAttention.
        x_in = x.unsqueeze(0)
        attn_out, _ = self.attn(x_in, x_in, x_in)
        x_mid = self.norm1(x_in + attn_out)
        x_out = self.norm2(x_mid + self.ffn(x_mid))
        return x_out.squeeze(0)


# ─────────────────────────────────────────────────────────────────────────────
# ProbeSegmenter: adds a channel-point branch on top of NeuronSegmenter.
# Neuron features: wvf + ACG + stPC (feature_type="all", exclude_stlfp=True).
# ─────────────────────────────────────────────────────────────────────────────

class ProbeSegmenter(NeuronSegmenter):
    def __init__(self,
                 n_channel_features: int,
                 ch_enc_hidden: tuple[int, ...] = (512, 64),
                 ch_enc_dropout: float = 0.336,
                 ch_enc_use_bn: bool = True,
                 type_embed_dim: int = 4,
                 **kwargs):
        # Parent's own `use_channel_features` (peak-channel MLP) is replaced.
        kwargs["use_channel_features"] = False
        # We always run the wvf + acg + stPC branches.
        kwargs.setdefault("feature_type", "all")
        kwargs.setdefault("exclude_stlfp", True)
        super().__init__(**kwargs)
        planes = kwargs.get("planes") or [32, 64, 128]
        feat_dim = kwargs.get("feat_dim", 32)
        self.voltage_ch_enc = VoltageChannelEncoder(
            in_dim=n_channel_features,
            out_dim=feat_dim,
            hidden_dims=tuple(ch_enc_hidden),
            dropout=ch_enc_dropout,
            use_batchnorm=ch_enc_use_bn,
        )
        self.ch_to_token = nn.Linear(feat_dim, planes[0])
        self.ch_gn = _gn(planes[0])
        # Modality embedding: concat a small learned vector + project back to
        # planes[0] so PT downstream shapes don't change. neuron=0, channel=1.
        self.type_embed_dim = int(type_embed_dim)
        self.type_emb = nn.Embedding(2, self.type_embed_dim)
        self.type_proj = nn.Linear(planes[0] + self.type_embed_dim, planes[0])
        # Optional global self-attention over channel tokens AFTER the PT decoder.
        # Set by the trainer (None means disabled). Built lazily so the parent
        # __init__ doesn't need a new arg.
        self.global_channel_attn: GlobalChannelAttention | None = None

    def forward(self,
                p0: torch.Tensor,
                wvf: torch.Tensor,
                acg: torch.Tensor,
                stpc: torch.Tensor,
                channel_pos: torch.Tensor,
                channel_feats: torch.Tensor,
                target_loc: torch.Tensor | None = None,
                wvf_mask: torch.Tensor | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        p0            : (N_n, 3)    neuron positions (probe-frame mm)
        wvf           : (N_n, 128)  single-channel waveforms (post-best-channel pick)
        acg           : (N_n, 10, 100)  3D ACG (second half)
        stpc          : (N_n, 1000) spike-triggered population coupling
        channel_pos   : (N_c, 3)    channel positions (probe-frame mm, NP1 geom)
        channel_feats : (N_c, F)    per-channel voltage features (z-scored)
        target_loc    : (N_n, 3)    optional per-neuron bregma (mm)
        returns (neur_logits (N_n, C), ch_logits (N_c, C))
        """
        p0 = p0.float()
        if target_loc is not None:
            target_loc = target_loc.float()

        # ── Neuron branch (mirrors NeuronSegmenter.forward "all" path
        #    at model.py:882-896 with exclude_stlfp=True). ──
        wvf_f = self._encode_wvf(wvf, wvf_mask)
        acg_f = self.acg_enc(acg.float())
        stpc_f = self.stpc_enc(stpc.float())
        parts = [wvf_f, acg_f, stpc_f]
        if self.use_target_loc:
            loc = _standardize_loc(target_loc) if self.normalize_loc else target_loc
            parts.append(loc)
        x_neur = self.fusion(torch.cat(parts, dim=-1))

        # ── Channel branch ──
        x_ch = self.voltage_ch_enc(channel_feats.float())
        x_ch = self.ch_gn(self.ch_to_token(x_ch))

        # Modality embedding via concat + linear projection back to planes[0].
        n_neur = x_neur.shape[0]
        n_ch = x_ch.shape[0]
        device = x_neur.device
        te_n = self.type_emb(torch.zeros(n_neur, dtype=torch.long, device=device))
        te_c = self.type_emb(torch.ones(n_ch, dtype=torch.long, device=device))
        x_neur = self.type_proj(torch.cat([x_neur, te_n], dim=-1))
        x_ch = self.type_proj(torch.cat([x_ch, te_c], dim=-1))

        # Concatenate into one cloud
        p_all = torch.cat([p0, channel_pos.float()], dim=0)
        x_all = torch.cat([x_neur, x_ch], dim=0)

        # PT encoder / decoder (content-agnostic; preserves p_all order at
        # output since enc1 has stride=1).
        p1, x1 = self._run_enc_stage(self.enc1, p_all, x_all)
        p2, x2 = self._run_enc_stage(self.enc2, p1, x1)
        p3, x3 = self._run_enc_stage(self.enc3, p2, x2)

        tu3 = self.dec3[0]
        x3d = tu3(p3, x3)
        for blk in self.dec3[1:]:
            x3d = blk(p3, x3d)

        tu2 = self.dec2[0]
        x2_proj = tu2.linear2(x3d)
        x2d = interpolation(p3, p2, x2_proj) + tu2.linear1(x2)
        for blk in self.dec2[1:]:
            x2d = blk(p2, x2d)

        tu1 = self.dec1[0]
        x1_proj = tu1.linear2(x2d)
        x1d = interpolation(p2, p1, x1_proj) + tu1.linear1(x1)
        for blk in self.dec1[1:]:
            x1d = blk(p1, x1d)

        # Optional global channel-only self-attention (TXF-style). Splits the
        # token sequence by modality, applies attention to the channel slice
        # only, then concatenates back. Order preserved.
        if self.global_channel_attn is not None:
            x_neur_out = x1d[:n_neur]
            x_ch_out = self.global_channel_attn(x1d[n_neur:])
            x1d = torch.cat([x_neur_out, x_ch_out], dim=0)

        logits = self.cls(x1d)
        return logits[:n_neur], logits[n_neur:]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset: per-cluster wvf+ACG+stPC + per-electrode voltage features.
# ─────────────────────────────────────────────────────────────────────────────

class CombinedDatasetWithChannels(CombinedDataset):
    """`CombinedDataset` + 3 extra tensors per sample:
        (channel_pos:(N_c,3), channel_feats:(N_c,F), channel_soft:(N_c,n_classes))
    where channel_soft is the atlas soft-label template queried at each
    electrode's *real* (histology) bregma position."""

    def __init__(self, *args,
                 features_pqt: str | Path,
                 feature_cols: list[str],
                 feature_mean: np.ndarray,
                 feature_std: np.ndarray,
                 channels_pqt_for_real: str | Path,
                 **kwargs):
        super().__init__(*args, **kwargs)
        import pandas as pd

        # NP1 channel geometry: (384, 3) probe-frame mm, z=0
        geom = get_np1_geometry().astype(np.float32) / 1000.0   # (384, 2) mm
        z = np.zeros((geom.shape[0], 1), dtype=np.float32)
        self._np1_pos = np.concatenate([geom, z], axis=1)

        # Per-pid (n_ch, F) z-scored voltage features
        self._channel_feats = load_channel_features(
            features_pqt, feature_cols, feature_mean, feature_std
        )
        self.n_channel_features = len(feature_cols)

        # Per-pid (n_ch, 3) real bregma (mm) — drives channel label lookup.
        ch_df = pd.read_parquet(channels_pqt_for_real, columns=["x", "y", "z"])
        self._channel_real_loc: dict[str, np.ndarray] = {}
        for pid, grp in ch_df.groupby(level="pid"):
            self._channel_real_loc[str(pid)] = (
                grp[["x", "y", "z"]].values.astype(np.float32) * 1e3   # m → mm
            )

        self._channel_soft_labels: dict[str, np.ndarray] = {}

    def _get_channel_soft(self, pid: str) -> np.ndarray:
        if pid in self._channel_soft_labels:
            return self._channel_soft_labels[pid]
        if self.ba is None:
            raise RuntimeError("ProbeSegmenter dataset requires self.ba (AllenAtlas)")
        bregma = self._channel_real_loc.get(pid)
        if bregma is None:
            n_cls = len(self.label2idx)
            return np.zeros((0, n_cls), dtype=np.float32)
        soft = bregma_to_soft_labels(bregma, self.label2idx, self.ba)
        self._channel_soft_labels[pid] = soft
        return soft

    def __getitem__(self, idx: int):
        pid = self.probe_pids[idx]
        out = super().__getitem__(idx)

        feats = self._channel_feats.get(pid)
        if feats is None:
            feats = np.zeros((0, self.n_channel_features), dtype=np.float32)
        soft = self._get_channel_soft(pid)
        n_ch = min(self._np1_pos.shape[0], feats.shape[0], soft.shape[0])
        ch_pos = self._np1_pos[:n_ch]
        ch_feats = feats[:n_ch]
        ch_soft = soft[:n_ch]
        return out + (
            torch.from_numpy(ch_pos),
            torch.from_numpy(ch_feats.astype(np.float32)),
            torch.from_numpy(ch_soft.astype(np.float32)),
        )


# ─────────────────────────────────────────────────────────────────────────────
# Class weights
# ─────────────────────────────────────────────────────────────────────────────

def compute_channel_class_weights(dataset: CombinedDatasetWithChannels,
                                  train_pids: list[str],
                                  n_classes: int,
                                  max_w: float = 10.0) -> np.ndarray:
    mass = np.zeros(n_classes, dtype=np.float64)
    for pid in train_pids:
        soft = dataset._get_channel_soft(str(pid))
        if soft.shape[0] == 0:
            continue
        mass += soft.sum(axis=0)
    total = max(1.0, mass.sum())
    w = total / (n_classes * np.maximum(mass, 1.0))
    w = np.minimum(w, max_w)
    w[mass == 0] = 0.0
    return w


# ─────────────────────────────────────────────────────────────────────────────
# DDP
# ─────────────────────────────────────────────────────────────────────────────

def setup_ddp() -> tuple[int, int, int]:
    if "RANK" not in os.environ:
        return 0, 0, 1
    backend = os.environ.get("DDP_BACKEND", "nccl")
    try:
        dist.init_process_group(backend=backend)
    except Exception as exc:
        print(f"[rank {os.environ.get('RANK')}] {backend} failed ({exc}); trying gloo")
        dist.init_process_group(backend="gloo")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


# ─────────────────────────────────────────────────────────────────────────────
# Dual-head run loop
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch_dual(model: nn.Module, loader: DataLoader,
                   neur_criterion, optimiser: torch.optim.Optimizer | None,
                   device: torch.device, n_classes: int,
                   rank: int = 0,
                   use_soft_labels: bool = False,
                   neur_class_weights: torch.Tensor | None = None,
                   ch_class_weights: torch.Tensor | None = None,
                   use_target_loc: bool = False,
                   channel_loss_weight: float = 1.0) -> dict:
    is_train = optimiser is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    n_valid = 0
    inter_n = np.zeros(n_classes); union_n = np.zeros(n_classes)
    pred_n  = np.zeros(n_classes); tgt_n   = np.zeros(n_classes)
    inter_c = np.zeros(n_classes); union_c = np.zeros(n_classes)
    pred_c  = np.zeros(n_classes); tgt_c   = np.zeros(n_classes)
    n_skipped = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            # batch layout (CombinedDatasetWithChannels):
            #   (probe_xyz, wvf, acg, stlfp, stpc, labels[, soft][, merfish][, bregma],
            #    ch_pos, ch_feats, ch_soft)
            ch_pos, ch_feats, ch_soft = batch[-3], batch[-2], batch[-1]
            head = batch[:-3]
            p, wvf, acg, _stlfp, stpc, labels = head[:6]
            idx = 6
            soft_targets = None
            if use_soft_labels and len(head) > idx:
                soft_targets = head[idx]; idx += 1
            bregma = head[idx] if (use_target_loc and len(head) > idx) else None

            if p.shape[0] < 4:
                n_skipped += 1
                continue

            p = p.to(device); labels = labels.to(device)
            wvf = wvf.to(device); acg = acg.to(device); stpc = stpc.to(device)
            if bregma is not None:
                bregma = bregma.to(device)
            ch_pos = ch_pos.to(device)
            ch_feats = ch_feats.to(device)
            ch_soft = ch_soft.to(device)
            if soft_targets is not None:
                soft_targets = soft_targets.to(device)

            try:
                neur_logits, ch_logits = model(
                    p, wvf=wvf, acg=acg, stpc=stpc,
                    channel_pos=ch_pos, channel_feats=ch_feats,
                    target_loc=bregma,
                )
                if soft_targets is not None:
                    neur_loss = soft_cross_entropy(neur_logits, soft_targets, neur_class_weights)
                else:
                    neur_loss = neur_criterion(neur_logits, labels)
                ch_loss = soft_cross_entropy(ch_logits, ch_soft, ch_class_weights)
                loss = neur_loss + channel_loss_weight * ch_loss
            except RuntimeError as e:
                n_skipped += 1
                if is_train:
                    optimiser.zero_grad()
                if is_main(rank):
                    print(f"  [skip] {e}")
                continue

            if is_train:
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()

            total_loss += loss.item()
            n_valid += 1

            pred = neur_logits.argmax(dim=-1).cpu().numpy()
            tgt = labels.cpu().numpy()
            ii, uu, hh = intersection_and_union(pred, tgt, n_classes)
            ph = np.histogram(pred.reshape(-1), bins=np.arange(n_classes + 1))[0]
            inter_n += ii; union_n += uu; pred_n += ph; tgt_n += hh

            ch_pred = ch_logits.argmax(dim=-1).cpu().numpy()
            ch_tgt = ch_soft.argmax(dim=-1).cpu().numpy()
            ii, uu, hh = intersection_and_union(ch_pred, ch_tgt, n_classes)
            ph = np.histogram(ch_pred.reshape(-1), bins=np.arange(n_classes + 1))[0]
            inter_c += ii; union_c += uu; pred_c += ph; tgt_c += hh

    if n_skipped and is_main(rank):
        print(f"  [skipped {n_skipped} batches]")

    if dist.is_initialized():
        stats = torch.tensor([total_loss, n_valid], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss, n_valid = stats.tolist()
        agg = np.stack([inter_n, union_n, pred_n, tgt_n,
                        inter_c, union_c, pred_c, tgt_c])
        agg_t = torch.from_numpy(agg).to(device)
        dist.all_reduce(agg_t, op=dist.ReduceOp.SUM)
        agg = agg_t.cpu().numpy()
        inter_n, union_n, pred_n, tgt_n = agg[0], agg[1], agg[2], agg[3]
        inter_c, union_c, pred_c, tgt_c = agg[4], agg[5], agg[6], agg[7]

    def _metrics(inter, union, pred, tgt):
        iou = inter / (union + 1e-8)
        miou = float(np.nanmean(iou[union > 0])) if (union > 0).any() else 0.0
        prec = inter / (pred + 1e-8)
        rec = inter / (tgt + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        present = tgt > 0
        macro_f1 = float(np.mean(f1[present])) if present.any() else 0.0
        return miou, macro_f1

    neur_miou, neur_f1 = _metrics(inter_n, union_n, pred_n, tgt_n)
    ch_miou, ch_f1 = _metrics(inter_c, union_c, pred_c, tgt_c)

    return {
        "loss": total_loss / max(n_valid, 1),
        "neur_miou": neur_miou, "neur_f1": neur_f1,
        "ch_miou": ch_miou, "ch_f1": ch_f1,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def _default_feature_cols() -> list[str]:
    """30 voltage feature columns used by the IBL classifier."""
    import ephys_atlas.features as _eaf
    from spike_ephys.config import FEATURE_LIST
    return sorted(set(_eaf.voltage_features_set(FEATURE_LIST)) | {"cor_ratio"})


def parse_args():
    p = argparse.ArgumentParser()
    # Data
    p.add_argument("--npz_dir", required=True,
                   help="wvf_3dacg NPZs (one per pid)")
    p.add_argument("--cell_agg_dir", required=True,
                   help="dir with good_clusters.pqt, good_stpc.npy, good_stlfp.npy")
    p.add_argument("--channels_pqt", required=True,
                   help="channels.pqt (x/y/z = real bregma; x_target/y_target/z_target = planned)")
    p.add_argument("--features_pqt", required=True,
                   help="raw_ephys_features_denoised.pqt (per-channel voltage features)")
    p.add_argument("--split_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--feature_list", default=None,
                   help="Comma-separated feature groups (default = "
                        "spike_ephys.config.FEATURE_LIST + cor_ratio → 30 cols)")
    # Optim
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", default=None)
    # Model
    p.add_argument("--feat_dim", type=int, default=32)
    p.add_argument("--use_soft_labels", action="store_true")
    p.add_argument("--use_target_loc", action="store_true",
                   help="Concat per-neuron peak bregma into the neuron fusion "
                        "(default off; the channel branch already carries bregma info).")
    p.add_argument("--exclude_root", action="store_true",
                   help="Drop neurons whose Cosmos region is 'root'.")
    # Channel encoder
    p.add_argument("--ch_enc_hidden", default="512,64")
    p.add_argument("--ch_enc_dropout", type=float, default=0.336)
    p.add_argument("--no_ch_batchnorm", action="store_true")
    # Loss
    p.add_argument("--channel_loss_weight", type=float, default=1.0)
    # Optuna sweep / early stopping
    p.add_argument("--metric", default="neur_miou",
                   choices=["neur_miou", "neur_f1", "ch_miou", "ch_f1", "combined_miou"],
                   help="Validation metric for best-checkpoint selection + early-stop "
                        "+ Optuna trial reporting. combined_miou = 0.5*neur+0.5*ch.")
    p.add_argument("--patience", type=int, default=0,
                   help="Early-stop after this many epochs without improvement "
                        "on --metric. 0 = disabled.")
    p.add_argument("--optuna_trial_state_file", default=None,
                   help="If set, write per-epoch state JSON here. Optuna driver "
                        "polls this file. If <path>.prune sentinel appears, "
                        "training exits with code 42.")
    # Architecture (sweepable)
    p.add_argument("--planes", default="32,64,128",
                   help="Comma-separated channel widths per PT stage.")
    p.add_argument("--nsample", default="8,16,16",
                   help="Comma-separated k-NN neighborhood sizes per PT stage.")
    p.add_argument("--share_planes", type=int, default=8)
    # Global channel attention (post-PT, TXF-style global attn over channels)
    p.add_argument("--use_global_channel_attn", action="store_true",
                   help="Add a single self-attention block over channel tokens "
                        "AFTER the PT decoder (mimics TXF global attention).")
    p.add_argument("--gattn_heads", type=int, default=4)
    p.add_argument("--gattn_ffn_mult", type=int, default=4)
    p.add_argument("--gattn_dropout", type=float, default=0.1)
    # Debug
    p.add_argument("--debug_one_batch", action="store_true",
                   help="Print one-batch sanity stats (frame range, ch_feat scale, "
                        "ch_soft mass, label distributions) and exit without training.")
    return p.parse_args()


def main():
    args = parse_args()
    rank, local_rank, world_size = setup_ddp()

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # ── Label mapping ────────────────────────────────────────────────────────
    label_path = out_dir / "label2idx.json"
    cell_agg_dir = Path(args.cell_agg_dir)
    pqt_path = cell_agg_dir / "good_clusters.pqt"
    if label_path.exists():
        label2idx = json.loads(label_path.read_text())
        if is_main(rank):
            print(f"Loaded {len(label2idx)} Cosmos labels from {label_path}")
    else:
        label2idx = build_label_mapping_from_pqt(pqt_path, exclude_root=args.exclude_root)
        if is_main(rank):
            label_path.write_text(json.dumps(label2idx, indent=2))
            print(f"  {len(label2idx)} regions → {label_path}")
    n_classes = len(label2idx)

    # ── Atlas ────────────────────────────────────────────────────────────────
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    # ── Splits ───────────────────────────────────────────────────────────────
    import pandas as pd
    all_pids = pd.read_parquet(pqt_path, columns=["pid"])["pid"].unique().tolist()
    pid_set = set(all_pids)
    split_dir = Path(args.split_dir)
    def _load(name: str) -> list[str]:
        pids = (split_dir / f"{name}.txt").read_text().split()
        return [p for p in pids if p in pid_set]
    train_pids = _load("train")
    val_pids = _load("val")
    test_pids = _load("test")
    if is_main(rank):
        print(f"Split: {len(train_pids)} train / {len(val_pids)} val / {len(test_pids)} test")

    # ── Voltage-feature stats (z-score, train set only) ──────────────────────
    feature_cols = (
        [c.strip() for c in args.feature_list.split(",")] if args.feature_list
        else _default_feature_cols()
    )
    stats_path = out_dir / "channel_feat_stats.npz"
    if stats_path.exists():
        d = np.load(stats_path, allow_pickle=False)
        if list(d["feature_cols"]) != list(feature_cols):
            raise ValueError("channel_feat_stats.npz feature_cols mismatch")
        feat_mean, feat_std = d["mean"], d["std"]
        if is_main(rank):
            print(f"Loaded channel-feat stats from {stats_path} (F={len(feature_cols)})")
    else:
        if is_main(rank):
            print(f"Computing channel-feat stats on {len(train_pids)} train PIDs ...")
        feat_mean, feat_std = compute_channel_feature_stats(
            args.features_pqt, feature_cols, train_pids
        )
        if is_main(rank):
            np.savez(stats_path, mean=feat_mean, std=feat_std,
                     feature_cols=np.array(feature_cols))
            print(f"  saved → {stats_path} (F={len(feature_cols)})")
        if dist.is_initialized():
            dist.barrier()

    # ── Datasets ─────────────────────────────────────────────────────────────
    stlfp_path = cell_agg_dir / "good_stlfp.npy"
    stpc_path = cell_agg_dir / "good_stpc.npy"
    common_ds_kw = dict(
        pqt_path=pqt_path,
        npz_dir=args.npz_dir,
        stlfp_path=stlfp_path,
        stpc_path=stpc_path,
        label2idx=label2idx,
        channels_pqt=args.channels_pqt if args.use_target_loc else None,
        features_pqt=args.features_pqt,
        feature_cols=feature_cols,
        feature_mean=feat_mean,
        feature_std=feat_std,
        channels_pqt_for_real=args.channels_pqt,
        return_bregma=args.use_target_loc,
    )
    train_ds = CombinedDatasetWithChannels(
        augment=True, pids=train_pids, **common_ds_kw,
    )
    val_ds = CombinedDatasetWithChannels(
        augment=False, pids=val_pids, **common_ds_kw,
    )
    test_ds = CombinedDatasetWithChannels(
        augment=False, pids=test_pids, **common_ds_kw,
    )
    for ds in (train_ds, val_ds, test_ds):
        ds.ba = ba
        if args.use_soft_labels:
            ds.use_soft_labels = True

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None
    train_loader = DataLoader(train_ds, batch_size=1,
                              shuffle=(train_sampler is None),
                              sampler=train_sampler,
                              collate_fn=collate_single, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            sampler=val_sampler,
                            collate_fn=collate_single, num_workers=4)

    # ── Debug: dump one-batch stats and exit ────────────────────────────────
    if args.debug_one_batch and is_main(rank):
        idx2label = {v: k for k, v in label2idx.items()}
        print("\n========= debug_one_batch (val_ds[0]) =========")
        # iterate val_loader for the first valid batch
        batch = None
        for b in val_loader:
            if b[0].shape[0] >= 4:
                batch = b; break
        if batch is None:
            print("no valid val batch found!"); return
        ch_pos, ch_feats, ch_soft = batch[-3], batch[-2], batch[-1]
        p, wvf, acg, _stlfp, stpc, labels = batch[:6]
        N_n, N_c = p.shape[0], ch_pos.shape[0]
        print(f"pid: {val_ds.probe_pids[0]}")
        print(f"shapes: p={tuple(p.shape)}  wvf={tuple(wvf.shape)}  "
              f"acg={tuple(acg.shape)}  stpc={tuple(stpc.shape)}  "
              f"ch_pos={tuple(ch_pos.shape)}  ch_feats={tuple(ch_feats.shape)}  "
              f"ch_soft={tuple(ch_soft.shape)}")
        print(f"\n[FRAME] neuron p (mm):  x[{p[:,0].min():.3f},{p[:,0].max():.3f}] "
              f"y[{p[:,1].min():.3f},{p[:,1].max():.3f}] "
              f"z[{p[:,2].min():.3f},{p[:,2].max():.3f}]")
        print(f"[FRAME] channel  (mm):  x[{ch_pos[:,0].min():.3f},{ch_pos[:,0].max():.3f}] "
              f"y[{ch_pos[:,1].min():.3f},{ch_pos[:,1].max():.3f}] "
              f"z[{ch_pos[:,2].min():.3f},{ch_pos[:,2].max():.3f}]   "
              f"(expect z==0)")

        print(f"\n[SCALE] ch_feats mean={ch_feats.mean():.4f} std={ch_feats.std():.4f}  "
              f"(expect ≈0/≈1 after z-score)")
        print(f"[SCALE] wvf   mean={wvf.mean():.4f}  std={wvf.std():.4f}")
        print(f"[SCALE] acg   mean={acg.mean():.4f}  std={acg.std():.4f}")
        print(f"[SCALE] stpc  mean={stpc.mean():.4f}  std={stpc.std():.4f}")

        soft_sum = ch_soft.sum(dim=-1)
        n_void = int((soft_sum < 0.5).sum())
        print(f"\n[CH_SOFT] row-sum  min={soft_sum.min():.3f}  median={soft_sum.median():.3f}  "
              f"max={soft_sum.max():.3f}  n_void(<0.5)={n_void}/{N_c}")
        print(f"[CH_SOFT] argmax distribution:")
        bc = torch.bincount(ch_soft.argmax(-1), minlength=n_classes)
        for i in range(n_classes):
            print(f"  {idx2label.get(i, f'c{i}'):<12} {int(bc[i]):>4}")
        print(f"\n[LABELS] neuron label distribution:")
        bc = torch.bincount(labels, minlength=n_classes)
        for i in range(n_classes):
            print(f"  {idx2label.get(i, f'c{i}'):<12} {int(bc[i]):>4}")

        # 3 more probes for variance
        print(f"\n=== quick scan: ch_soft mass for first 5 val probes ===")
        for i, b in enumerate(val_loader):
            if i >= 5: break
            ss = b[-1].sum(-1)
            print(f"  pid {val_ds.probe_pids[i]}  N_ch={b[-1].shape[0]}  "
                  f"n_void={int((ss < 0.5).sum())}/{b[-1].shape[0]}  "
                  f"row_sum med={ss.median():.3f}")
        print("\n========= done debug_one_batch =========\n")
        return

    # ── Class weights ────────────────────────────────────────────────────────
    if is_main(rank):
        print("Computing class weights (neurons: cluster-acronym counts; channels: soft mass) …")
    from iblatlas.regions import BrainRegions
    from spike_ephys.pt_segmentation.dataset import acronym_to_cosmos_idx
    _br = BrainRegions()
    neur_counts = np.zeros(n_classes, dtype=np.float64)
    for pid in train_pids:
        idxs = train_ds.pid_to_indices.get(pid)
        if idxs is None or len(idxs) == 0:
            continue
        acrs = train_ds.acronyms[idxs]
        if args.exclude_root:
            cosmos = _br.acronym2acronym(np.asarray(acrs).astype(str), mapping="Cosmos")
            acrs = np.asarray(acrs)[cosmos != "root"]
        labs = acronym_to_cosmos_idx(np.asarray(acrs), label2idx, _br)
        for lab in labs:
            neur_counts[int(lab)] += 1
    total_n = max(1.0, neur_counts.sum())
    neur_w = total_n / (n_classes * np.maximum(neur_counts, 1))
    neur_w = np.minimum(neur_w, 10.0)
    neur_w[neur_counts == 0] = 0.0
    neur_w_t = torch.from_numpy(neur_w).float().to(device)

    ch_w = compute_channel_class_weights(train_ds, train_pids, n_classes)
    ch_w_t = torch.from_numpy(ch_w).float().to(device)

    if is_main(rank):
        idx2label = {v: k for k, v in label2idx.items()}
        print(f"  {'class':<12} {'n_neur':>10} {'w_neur':>8} {'w_ch':>8}")
        for i in range(n_classes):
            print(f"  {idx2label[i]:<12} {int(neur_counts[i]):>10,} "
                  f"{neur_w[i]:>8.3f} {ch_w[i]:>8.3f}")

    # ── Model ────────────────────────────────────────────────────────────────
    ch_enc_hidden = tuple(int(x) for x in args.ch_enc_hidden.split(","))
    planes = [int(x) for x in args.planes.split(",")]
    nsamples = [int(x) for x in args.nsample.split(",")]
    model = ProbeSegmenter(
        n_channel_features=len(feature_cols),
        ch_enc_hidden=ch_enc_hidden,
        ch_enc_dropout=args.ch_enc_dropout,
        ch_enc_use_bn=(not args.no_ch_batchnorm),
        # Parent NeuronSegmenter kwargs:
        n_classes=n_classes,
        feat_dim=args.feat_dim,
        use_target_loc=args.use_target_loc,
        normalize_loc=True,
        feature_type="all",
        exclude_stlfp=True,
        planes=planes,
        nsamples=nsamples,
        share_planes=args.share_planes,
    ).to(device)

    # Optional global channel attention block (post-decoder)
    if args.use_global_channel_attn:
        model.global_channel_attn = GlobalChannelAttention(
            dim=planes[0], n_heads=args.gattn_heads,
            ffn_mult=args.gattn_ffn_mult, dropout=args.gattn_dropout,
        ).to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    if is_main(rank):
        raw = model.module if world_size > 1 else model
        print(f"Model params: {sum(p.numel() for p in raw.parameters()):,}  GPUs={world_size}  "
              f"global_channel_attn={args.use_global_channel_attn}")

    neur_criterion = nn.CrossEntropyLoss(weight=neur_w_t, label_smoothing=0.1)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    warmup_epochs = max(0, int(args.warmup_epochs))
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(
            optimiser, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
        )
        cos = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, T_max=max(1, args.epochs - warmup_epochs)
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimiser, [warmup, cos], milestones=[warmup_epochs]
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    start_epoch = 0
    best_miou = 0.0
    best_metric = -float("inf")
    no_improve = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        raw = model.module if world_size > 1 else model
        raw.load_state_dict(ckpt["model"])
        optimiser.load_state_dict(ckpt["optimiser"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_miou = ckpt.get("best_miou", 0.0)

    # ── Loop ─────────────────────────────────────────────────────────────────
    log_path = out_dir / "train_log.csv"
    log_file = None
    if is_main(rank):
        write_header = (not log_path.exists()) or log_path.stat().st_size == 0 or start_epoch == 0
        log_file = open(log_path, "a")
        if write_header:
            log_file.write("epoch,train_loss,tr_neur_miou,tr_neur_f1,tr_ch_miou,tr_ch_f1,"
                           "val_loss,va_neur_miou,va_neur_f1,va_ch_miou,va_ch_f1,lr\n")

    kw = dict(
        use_soft_labels=args.use_soft_labels,
        neur_class_weights=neur_w_t,
        ch_class_weights=ch_w_t,
        use_target_loc=args.use_target_loc,
        channel_loss_weight=args.channel_loss_weight,
    )

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        tr = run_epoch_dual(model, train_loader, neur_criterion, optimiser,
                            device, n_classes, rank, **kw)
        va = run_epoch_dual(model, val_loader, neur_criterion, None,
                            device, n_classes, rank, **kw)
        scheduler.step()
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
                f"{va['ch_miou']:.6f},{va['ch_f1']:.6f},{lr_now:.2e}\n")
            log_file.flush()

            raw = model.module if world_size > 1 else model
            ckpt = {"epoch": epoch, "model": raw.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_miou": best_miou,
                    "best_metric": best_metric,
                    "metric_name": args.metric}
            torch.save(ckpt, out_dir / "last_model.pth")
            if va["neur_miou"] > best_miou:
                best_miou = va["neur_miou"]
                ckpt["best_miou"] = best_miou
            # Track best by --metric for early-stop / Optuna
            if args.metric == "combined_miou":
                cur = 0.5 * va["neur_miou"] + 0.5 * va["ch_miou"]
            else:
                cur = va[args.metric]
            improved = cur > best_metric
            if improved:
                best_metric = cur
                ckpt["best_metric"] = best_metric
                torch.save(ckpt, out_dir / "best_model.pth")
                print(f"  ↑ New best {args.metric} = {best_metric:.4f}")
            no_improve = 0 if improved else no_improve + 1

            # Optuna trial state (atomic write).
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
                    "best_metric": best_metric,
                    "metric_name": args.metric,
                    "no_improve": no_improve,
                }
                tmp_path.write_text(json.dumps(payload))
                tmp_path.replace(state_path)
                # Driver signals prune by writing <state_file>.prune sentinel.
                prune_path = state_path.with_suffix(state_path.suffix + ".prune")
                if prune_path.exists():
                    print(f"  [optuna] prune signal received, exiting with code 42")
                    if log_file is not None:
                        log_file.close()
                    import sys as _sys
                    _sys.exit(42)

        # Early stopping (broadcast decision across ranks)
        early_stop = (args.patience > 0 and no_improve >= args.patience and is_main(rank))
        if dist.is_initialized():
            stop_t = torch.tensor([1 if early_stop else 0], dtype=torch.int, device=device)
            dist.broadcast(stop_t, src=0)
            early_stop = bool(stop_t.item())
        if early_stop:
            if is_main(rank):
                print(f"  [early-stop] no improvement on {args.metric} for "
                      f"{args.patience} epochs (best={best_metric:.4f})")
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
        te = run_epoch_dual(raw, test_loader, neur_criterion, None,
                            device, n_classes, 0, **kw)
        print(f"[TEST] L={te['loss']:.4f} N-mIoU={te['neur_miou']:.4f} "
              f"N-F1={te['neur_f1']:.4f} C-mIoU={te['ch_miou']:.4f} "
              f"C-F1={te['ch_f1']:.4f}")
        (out_dir / "test_metrics.json").write_text(json.dumps(te, indent=2))


if __name__ == "__main__":
    main()
