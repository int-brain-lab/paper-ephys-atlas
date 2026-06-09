"""
Training script for NeuronSegmenter (Point Transformer brain region decoder).

Usage (single GPU):
    python train.py --npz_dir /path/to/npz --out_dir /path/to/run

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 train.py --npz_dir /path/to/npz --out_dir /path/to/run
"""

import argparse
import json
import os
import random
import sys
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
    RealProbeDataset, SimulatedProbeDataset, MixedDataset,
    CellAggregateDataset, CombinedDataset, SimulatedCombinedDataset,
    TargetOnlyDataset,
    build_label_mapping, build_label_mapping_from_pqt,
    has_valid_waveforms, acronym_to_cosmos_idx,
    load_channel_features, compute_channel_feature_stats,
)
from spike_ephys.pt_segmentation.model import NeuronSegmenter


# ─────────────────────────────────────────────────────────────────────────────
# DDP helpers
# ─────────────────────────────────────────────────────────────────────────────

def setup_ddp():
    """Initialize DDP if launched via torchrun. Returns (rank, local_rank, world_size)."""
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main(rank: int) -> bool:
    return rank == 0


# ─────────────────────────────────────────────────────────────────────────────
# Soft cross-entropy loss
# ─────────────────────────────────────────────────────────────────────────────

def soft_cross_entropy(logits, soft_targets, class_weights=None):
    """CE loss with soft probability targets, with optional class weighting.

    Args:
        logits: (N, C) raw model output
        soft_targets: (N, C) probability targets (sum to 1 per row)
        class_weights: (C,) per-class weights (inverse frequency), or None
    """
    log_probs = torch.log_softmax(logits, dim=-1)         # (N, C)
    per_sample = -(soft_targets * log_probs).sum(dim=-1)   # (N,)
    if class_weights is not None:
        # Weight each sample by the expected class weight under its soft target
        sample_weights = (soft_targets * class_weights.unsqueeze(0)).sum(dim=-1)  # (N,)
        return (per_sample * sample_weights).mean()
    return per_sample.mean()


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers (adapted from POSTECH common_util.py)
# ─────────────────────────────────────────────────────────────────────────────

def intersection_and_union(pred: np.ndarray, target: np.ndarray,
                            n_classes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pred   = pred.reshape(-1)
    target = target.reshape(-1)
    inter_hist, _ = np.histogram(pred[pred == target], bins=np.arange(n_classes + 1))
    pred_hist,  _ = np.histogram(pred,   bins=np.arange(n_classes + 1))
    tgt_hist,   _ = np.histogram(target, bins=np.arange(n_classes + 1))
    union = pred_hist + tgt_hist - inter_hist
    return inter_hist, union, tgt_hist


# ─────────────────────────────────────────────────────────────────────────────
# Collate: batch_size=1 so just unwrap the list-of-1
# ─────────────────────────────────────────────────────────────────────────────

def collate_single(batch):
    return batch[0]   # (p, wvf, acg, labels) — each a 2-D tensor


# ─────────────────────────────────────────────────────────────────────────────
# One-epoch train / eval loops
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model: nn.Module, loader: DataLoader,
              criterion, optimiser: torch.optim.Optimizer | None,
              device: torch.device, n_classes: int,
              rank: int = 0, use_soft_labels: bool = False,
              class_weights: torch.Tensor | None = None,
              use_target_loc: bool = False,
              n_merfish: int = 0, merfish_weight: float = 0.1,
              merfish_only: bool = False,
              use_merfish_pca: bool = False,
              feature_type: str = "wvf_acg",
              use_channel_features: bool = False,
              root_idx: int | None = None) -> dict:
    is_train = optimiser is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = total_seen = 0
    n_valid = 0
    inter_sum = np.zeros(n_classes)
    union_sum = np.zeros(n_classes)
    pred_sum  = np.zeros(n_classes)   # per-class prediction counts (for F1)
    tgt_sum   = np.zeros(n_classes)   # per-class target counts (for F1)

    n_skipped = 0
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            # Unpack batch depending on feature type
            # wvf_acg: (p, wvf, acg, labels[, soft][, merfish][, bregma])
            # stlfp/stpc: (p, signal_1d, labels[, soft][, merfish][, bregma])
            # all: (p, wvf, acg, stlfp, stpc, labels[, soft][, merfish][, bregma])
            # target_only: (p, labels[, soft][, merfish], bregma)
            stlfp_t = stpc_t = signal_1d = None
            if feature_type == "target_only":
                p, labels = batch[0], batch[1]
                wvf = acg = None
                idx = 2
            elif feature_type == "all":
                p, wvf, acg = batch[0], batch[1], batch[2]
                stlfp_t, stpc_t, labels = batch[3], batch[4], batch[5]
                idx = 6
            elif feature_type in ("stlfp", "stpc"):
                p, signal_1d, labels = batch[0], batch[1], batch[2]
                wvf = acg = None
                idx = 3
            else:
                p, wvf, acg, labels = batch[0], batch[1], batch[2], batch[3]
                idx = 4
            soft_targets = None
            if use_soft_labels and len(batch) > idx:
                soft_targets = batch[idx]; idx += 1
            merfish_targets = None
            if n_merfish > 0 and len(batch) > idx:
                merfish_targets = batch[idx]; idx += 1
            # Channel features are appended last (after bregma) in the dataset.
            channel_features = batch[-1] if use_channel_features else None
            bregma_idx = -2 if use_channel_features else -1
            bregma = batch[bregma_idx] if use_target_loc else None

            # Skip degenerate point clouds (too few neurons for the U-Net)
            if p.shape[0] < 4:
                n_skipped += 1
                continue

            p      = p.to(device)
            labels = labels.to(device)
            if wvf is not None:
                wvf = wvf.to(device)
            if acg is not None:
                acg = acg.to(device)
            if signal_1d is not None:
                signal_1d = signal_1d.to(device)
            if stlfp_t is not None:
                stlfp_t = stlfp_t.to(device)
            if stpc_t is not None:
                stpc_t = stpc_t.to(device)
            if bregma is not None:
                bregma = bregma.to(device)
            if channel_features is not None:
                channel_features = channel_features.to(device)

            try:
                out = model(p, wvf=wvf, acg=acg, signal_1d=signal_1d,
                            stlfp=stlfp_t, stpc=stpc_t,
                            target_loc=bregma,
                            channel_features=channel_features)
                logits = out[0] if isinstance(out, tuple) else out
                merfish_logits = out[1] if isinstance(out, tuple) and len(out) > 1 else None

                if merfish_only:
                    # MERFISH-only: sole loss
                    merfish_targets = merfish_targets.to(device)
                    if use_merfish_pca:
                        loss = F.mse_loss(merfish_logits, merfish_targets)
                    else:
                        loss = F.kl_div(F.log_softmax(merfish_logits, dim=-1),
                                        merfish_targets, reduction='batchmean')
                else:
                    if soft_targets is not None:
                        soft_targets = soft_targets.to(device)
                        loss = soft_cross_entropy(logits, soft_targets, class_weights)
                    else:
                        loss = criterion(logits, labels)
                    # MERFISH auxiliary loss
                    if merfish_logits is not None and merfish_targets is not None:
                        merfish_targets = merfish_targets.to(device)
                        if use_merfish_pca:
                            merfish_loss = F.mse_loss(merfish_logits, merfish_targets)
                        else:
                            merfish_loss = F.kl_div(F.log_softmax(merfish_logits, dim=-1),
                                                    merfish_targets, reduction='batchmean')
                        loss = loss + merfish_weight * merfish_loss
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
            n_valid    += 1

            if not merfish_only:
                pred = logits.argmax(dim=-1)
                total_correct += (pred == labels).sum().item()
                total_seen    += labels.numel()

                inter, union, tgt_hist = intersection_and_union(
                    pred.cpu().numpy(), labels.cpu().numpy(), n_classes)
                pred_hist = np.histogram(pred.cpu().numpy().reshape(-1),
                                         bins=np.arange(n_classes + 1))[0]
                inter_sum += inter
                union_sum += union
                pred_sum  += pred_hist
                tgt_sum   += tgt_hist

    if n_skipped and is_main(rank):
        print(f"  [skipped {n_skipped} batches]")

    # Aggregate metrics across ranks for DDP
    if dist.is_initialized():
        stats = torch.tensor([total_loss, total_correct, total_seen, n_valid],
                             dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss, total_correct, total_seen, n_valid = stats.tolist()

        agg = np.stack([inter_sum, union_sum, pred_sum, tgt_sum])  # (4, C)
        agg_t = torch.from_numpy(agg).to(device)
        dist.all_reduce(agg_t, op=dist.ReduceOp.SUM)
        agg = agg_t.cpu().numpy()
        inter_sum, union_sum, pred_sum, tgt_sum = agg[0], agg[1], agg[2], agg[3]

    iou_per_class = inter_sum / (union_sum + 1e-8)
    present = tgt_sum > 0
    miou = float(np.nanmean(iou_per_class[union_sum > 0])) if (union_sum > 0).any() else 0.0

    # Macro F1: per-class precision & recall, then average
    precision = inter_sum / (pred_sum + 1e-8)
    recall    = inter_sum / (tgt_sum + 1e-8)
    f1_per_class = 2 * precision * recall / (precision + recall + 1e-8)
    macro_f1 = float(np.mean(f1_per_class[present])) if present.any() else 0.0

    # Variants excluding the "root" Cosmos class (Allen leftover bucket)
    if root_idx is not None:
        no_root = present.copy()
        no_root[root_idx] = False
        nr_iou_mask = (union_sum > 0).copy()
        nr_iou_mask[root_idx] = False
        miou_no_root = float(np.nanmean(iou_per_class[nr_iou_mask])) if nr_iou_mask.any() else 0.0
        macro_f1_no_root = float(np.mean(f1_per_class[no_root])) if no_root.any() else 0.0
    else:
        miou_no_root = miou
        macro_f1_no_root = macro_f1

    acc  = total_correct / max(total_seen, 1)
    loss_avg = total_loss / max(n_valid, 1)
    return {"loss": loss_avg, "acc": acc,
            "miou": miou, "miou_no_root": miou_no_root,
            "macro_f1": macro_f1, "macro_f1_no_root": macro_f1_no_root}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz_dir",  default="/mnt/home/hyu10/ceph/ephys-atlas/wvf_3dacg")
    p.add_argument("--out_dir",  default="/tmp/pt_seg_run")
    p.add_argument("--epochs",   type=int,   default=200)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--wd",       type=float, default=1e-4)
    p.add_argument("--p_sim",    type=float, default=0.5,
                   help="Fraction of training steps drawn from simulated probes")
    p.add_argument("--sim_r_mm", type=float, default=0.5,
                   help="Cylinder radius (mm) for simulated probe sampling")
    p.add_argument("--n_sim",    type=int,   default=2000,
                   help="Number of simulated samples per epoch")
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--split_dir", default=None,
                   help="Dir with train.txt/val.txt/test.txt PID lists (overrides val_frac)")
    p.add_argument("--seed",     type=int,   default=42)
    p.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume",   default=None, help="Path to checkpoint to resume from")
    p.add_argument("--use_soft_labels", action="store_true",
                   help="Use atlas soft probability labels instead of hard CE")
    p.add_argument("--wvf_only", action="store_true",
                   help="Waveform-only ablation (no ACG encoder)")
    p.add_argument("--nemo_ckpt", default=None,
                   help="Path to NEMO checkpoint to init wvf/acg encoders")
    p.add_argument("--freeze_nemo", action="store_true",
                   help="Freeze NEMO encoder weights (only train projection + PT)")
    p.add_argument("--feat_dim", type=int, default=32,
                   help="Encoder output / fusion dimension (default 32)")
    p.add_argument("--use_target_loc", action="store_true",
                   help="Concatenate target XYZ into feature fusion")
    p.add_argument("--normalize_loc", action="store_true",
                   help="Fixed z-score standardization of target coords")
    p.add_argument("--channels_pqt", default=None,
                   help="Path to channels.pqt for per-channel target locations")
    p.add_argument("--merfish_level", default=None, choices=["class", "subclass", "neurotransmitter"],
                   help="MERFISH cell-type level for auxiliary prediction head")
    p.add_argument("--merfish_weight", type=float, default=0.1,
                   help="Weight for MERFISH auxiliary loss (default 0.1)")
    p.add_argument("--merfish_only", action="store_true",
                   help="MERFISH-only mode: predict cell-type distribution only, no region head")
    p.add_argument("--merfish_pca", type=int, default=0,
                   help="Predict top K PCs of MERFISH distribution (0=disabled, use full KL)")
    p.add_argument("--feature_type", default="wvf_acg",
                   choices=["wvf_acg", "stlfp", "stpc", "all", "target_only"],
                   help="Input feature type: wvf_acg (default), stlfp, stpc, all, or target_only")
    p.add_argument("--cell_agg_dir", default=None,
                   help="Path to cell_aggregates dir (required for stlfp/stpc)")
    p.add_argument("--exclude_stlfp", action="store_true",
                   help="With feature_type=all: drop the stLFP branch (wvf+acg+stpc only).")
    p.add_argument("--multichan_wvf", action="store_true",
                   help="Use multichannel waveform encoder (N,128,40) instead of (N,128)")
    p.add_argument("--wvf_n_channels", type=int, default=40,
                   help="Number of channels for multichan wvf encoder")
    p.add_argument("--multichan_initial_conv", action="store_true",
                   help="Use 1x1 full-height conv before MLP in multichan encoder")
    p.add_argument("--multichan_hidden", type=str, default="1024,512",
                   help="Comma-separated hidden dims for multichan MLP (default 1024,512)")
    p.add_argument("--wvf_aug_shift", type=int, default=2,
                   help="Channel-window shift range (±shift channels, zero-pad). 0 disables.")
    p.add_argument("--wvf_aug_dropout", type=float, default=0.075,
                   help="Per-channel dropout probability for multichan wvf augmentation.")
    p.add_argument("--wvf_aug_noise", type=float, default=0.02,
                   help="Per-channel Gaussian noise sigma (on normalized scale).")
    p.add_argument("--use_channel_features", action="store_true",
                   help="Concatenate per-channel voltage features (predictor.py-style) into fusion.")
    p.add_argument("--features_pqt", default=None,
                   help="Path to raw_ephys_features_denoised.pqt (required when --use_channel_features).")
    p.add_argument("--feature_list", default=None,
                   help="Comma-separated FEATURE_LIST groups (default: spike_ephys.config.FEATURE_LIST).")
    p.add_argument("--ch_feat_hidden", type=int, default=128,
                   help="Hidden width of the per-channel feature MLP encoder.")
    p.add_argument("--exclude_root", action="store_true",
                   help="Drop neurons whose Cosmos region is 'root' from train/val/test.")
    p.add_argument("--share_planes", type=int, default=8,
                   help="Point Transformer attention head-sharing factor (default 8).")
    p.add_argument("--nsample", default="8,16,16",
                   help="Comma-separated k-NN neighborhood sizes per PT stage (default 8,16,16).")
    p.add_argument("--planes", default="32,64,128",
                   help="Comma-separated channel widths per PT stage (default 32,64,128).")
    p.add_argument("--mlp_classifier", action="store_true",
                   help="Skip the Point Transformer U-Net entirely; classify each neuron "
                        "from its fused encoder features (per-neuron MLP baseline, no spatial context).")
    p.add_argument("--use_nemo_augs", action="store_true",
                   help="Apply NEMO-style modality-specific augmentations "
                        "(wvf amp_jitter+gaussian_noise, ACG smooth+jitter+amp+gauss+pepper, "
                        "stPC amp+gauss). Only effective for feature_type=all today.")
    p.add_argument("--metric", default="miou",
                   choices=["miou", "miou_no_root", "macro_f1", "macro_f1_no_root"],
                   help="Metric for best-checkpoint selection, --patience tracking, "
                        "and Optuna trial.report (default: miou; backward compat).")
    p.add_argument("--patience", type=int, default=0,
                   help="Early-stop after this many epochs without improvement on --metric. "
                        "0 = disabled (run all --epochs).")
    p.add_argument("--optuna_trial_state_file", default=None,
                   help="If set, dump per-epoch metrics JSON to this path. The wrapping "
                        "Optuna driver polls it for trial.report / trial.should_prune. "
                        "If wrapper writes <path>.prune sentinel, training exits with code 42.")
    p.add_argument("--latent_npz", default=None,
                   help="Path to precomputed stage-1 latents (e.g. "
                        "all_pids_with_stage1_latents.npz with keys waveform_latent, "
                        "acg_latent, pid, cluster_ids). When set, datasets yield latents "
                        "in place of raw wvf/acg, and wvf_encoder/acg_encoder default to 'latent'.")
    p.add_argument("--wvf_encoder", default=None,
                   choices=["mlp", "multichan", "resnet", "latent"],
                   help="Waveform encoder. Default: 'latent' if --latent_npz else 'mlp'.")
    p.add_argument("--acg_encoder", default=None,
                   choices=["cnn", "resnet", "latent"],
                   help="ACG encoder. Default: 'latent' if --latent_npz else 'cnn'.")
    p.add_argument("--wvf_latent_dim", type=int, default=64,
                   help="Input dim of waveform latents when --wvf_encoder=latent (default 64).")
    p.add_argument("--acg_latent_dim", type=int, default=64,
                   help="Input dim of ACG latents when --acg_encoder=latent (default 64).")
    p.add_argument("--latent_hidden", type=int, default=128,
                   help="Hidden width of LatentEncoder MLP (default 128).")
    p.add_argument("--latent_dropout", type=float, default=0.1,
                   help="Dropout in LatentEncoder MLP (default 0.1).")
    args = p.parse_args()
    # Resolve encoder defaults based on --latent_npz
    if args.wvf_encoder is None:
        args.wvf_encoder = "latent" if args.latent_npz else "mlp"
    if args.acg_encoder is None:
        args.acg_encoder = "latent" if args.latent_npz else "cnn"
    return args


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
    use_cell_agg = args.feature_type in ("stlfp", "stpc", "all", "target_only")
    if use_cell_agg and args.cell_agg_dir is None:
        raise ValueError("--cell_agg_dir required for stlfp/stpc/all/target_only feature_type")
    if args.feature_type == "target_only" and not args.use_target_loc:
        raise ValueError("--use_target_loc required for feature_type=target_only")
    if args.use_channel_features and use_cell_agg:
        raise NotImplementedError(
            "--use_channel_features currently only supports feature_type=wvf_acg (NPZ path)")
    feature_cols: list | None = None
    feat_mean = feat_std = None

    label_path = out_dir / "label2idx.json"
    if label_path.exists():
        label2idx = json.loads(label_path.read_text())
        if is_main(rank):
            print(f"Loaded {len(label2idx)} Cosmos labels from {label_path}")
    else:
        if is_main(rank):
            print("Building Cosmos label mapping …")
        if use_cell_agg:
            pqt_path = Path(args.cell_agg_dir) / "good_clusters.pqt"
            label2idx = build_label_mapping_from_pqt(pqt_path, exclude_root=args.exclude_root)
        else:
            label2idx = build_label_mapping(args.npz_dir, exclude_root=args.exclude_root)
        if is_main(rank):
            label_path.write_text(json.dumps(label2idx, indent=2))
            print(f"  {len(label2idx)} regions → {label_path}")
    n_classes = len(label2idx)

    # ── Datasets ─────────────────────────────────────────────────────────────
    if use_cell_agg:
        # ── Cell-aggregate path (stlfp / stpc / all) ────────────────────────
        agg_dir = Path(args.cell_agg_dir)
        pqt_path = agg_dir / "good_clusters.pqt"

        # Split PIDs for train / val
        import pandas as pd
        all_pids = pd.read_parquet(pqt_path, columns=["pid"])["pid"].unique().tolist()

        if args.split_dir:
            split_dir = Path(args.split_dir)
            def _load_split_pids(name):
                pids = (split_dir / f"{name}.txt").read_text().split()
                valid = [p for p in pids if p in set(all_pids)]
                if is_main(rank):
                    print(f"  {name}: {len(valid)}/{len(pids)} PIDs in pqt")
                return valid
            train_pids = _load_split_pids("train")
            val_pids   = _load_split_pids("val")
        else:
            rng = np.random.default_rng(args.seed)
            n_val = max(1, int(len(all_pids) * args.val_frac))
            val_set = set(rng.choice(all_pids, n_val, replace=False).tolist())
            train_pids = [p for p in all_pids if p not in val_set]
            val_pids   = [p for p in all_pids if p in val_set]

        if is_main(rank):
            print(f"Split: {len(train_pids)} train / {len(val_pids)} val probes "
                  f"({args.feature_type})")

        _ch_pqt = args.channels_pqt if args.use_target_loc else None
        if args.feature_type == "target_only":
            train_real = TargetOnlyDataset(
                pqt_path, label2idx, augment=True,
                pids=train_pids, channels_pqt=_ch_pqt)
            val_real = TargetOnlyDataset(
                pqt_path, label2idx, augment=False,
                pids=val_pids, channels_pqt=_ch_pqt)
        elif args.feature_type == "all":
            stlfp_path = agg_dir / "good_stlfp.npy"
            stpc_path = agg_dir / "good_stpc.npy"
            train_real = CombinedDataset(
                pqt_path, args.npz_dir, stlfp_path, stpc_path, label2idx,
                augment=True, return_bregma=args.use_target_loc,
                pids=train_pids, channels_pqt=_ch_pqt,
                use_nemo_augs=args.use_nemo_augs,
                latent_npz=args.latent_npz)
            val_real = CombinedDataset(
                pqt_path, args.npz_dir, stlfp_path, stpc_path, label2idx,
                augment=False, return_bregma=args.use_target_loc,
                pids=val_pids, channels_pqt=_ch_pqt,
                latent_npz=args.latent_npz)
        else:
            feat_file = agg_dir / f"good_{args.feature_type}.npy"
            train_real = CellAggregateDataset(
                pqt_path, feat_file, args.feature_type, label2idx,
                augment=True, return_bregma=args.use_target_loc,
                pids=train_pids, channels_pqt=_ch_pqt)
            val_real = CellAggregateDataset(
                pqt_path, feat_file, args.feature_type, label2idx,
                augment=False, return_bregma=args.use_target_loc,
                pids=val_pids, channels_pqt=_ch_pqt)

        need_atlas = args.use_soft_labels or args.merfish_level
        _ba = None
        if need_atlas:
            from iblatlas.atlas import AllenAtlas
            _ba = AllenAtlas(25)
        if args.use_soft_labels:
            train_real.use_soft_labels = True
            val_real.use_soft_labels = True
            train_real.ba = _ba; val_real.ba = _ba
            if is_main(rank):
                print("Soft labels enabled")
        if args.merfish_level:
            train_real.merfish_level = args.merfish_level
            val_real.merfish_level = args.merfish_level
            train_real.ba = _ba; val_real.ba = _ba

        # Optional simulated probes (only for feature_type="all" right now).
        train_ds = train_real
        if args.feature_type == "all" and args.p_sim > 0 and args.n_sim > 0:
            train_pid_files = [Path(args.npz_dir) / f"{p}_wvf_3dacg.npz"
                               for p in train_pids
                               if (Path(args.npz_dir) / f"{p}_wvf_3dacg.npz").exists()]
            sim_real = SimulatedCombinedDataset(
                npz_dir=args.npz_dir, label2idx=label2idx,
                pqt_path=pqt_path,
                stlfp_path=stlfp_path, stpc_path=stpc_path,
                r_mm=args.sim_r_mm, n_samples=args.n_sim,
                augment=True, files=train_pid_files,
                use_soft_labels=args.use_soft_labels,
                return_bregma=args.use_target_loc,
                merfish_level=args.merfish_level,
                channels_pqt=_ch_pqt,
                multichan_wvf=args.multichan_wvf,
                wvf_aug_shift=args.wvf_aug_shift,
                wvf_aug_dropout=args.wvf_aug_dropout,
                wvf_aug_noise=args.wvf_aug_noise,
                drop_root=args.exclude_root,
                use_nemo_augs=args.use_nemo_augs,
                latent_npz=args.latent_npz,
            )
            train_ds = MixedDataset(train_real, sim_real,
                                    p_sim=args.p_sim, total_samples=args.n_sim)
            if is_main(rank):
                print(f"[train] Mixing real ({len(train_real)} probes) with "
                      f"sim (n_sim={args.n_sim}, r_mm={args.sim_r_mm}) at p_sim={args.p_sim}")

        train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
        val_sampler   = DistributedSampler(val_real, shuffle=False) if world_size > 1 else None
        train_loader = DataLoader(train_ds, batch_size=1,
                                  shuffle=(train_sampler is None),
                                  sampler=train_sampler,
                                  collate_fn=collate_single, num_workers=4)
        val_loader   = DataLoader(val_real, batch_size=1,
                                  shuffle=False,
                                  sampler=val_sampler,
                                  collate_fn=collate_single, num_workers=4)
        train_npz = None

    else:
        # ── NPZ path (wvf_acg, original) ────────────────────────────────────
        all_npz_raw = sorted(Path(args.npz_dir).glob("*_wvf_3dacg.npz"))
        all_npz = [f for f in all_npz_raw if has_valid_waveforms(f)]
        if is_main(rank):
            print(f"Valid probes (non-NaN waveforms): {len(all_npz)}/{len(all_npz_raw)}")

        if args.split_dir:
            split_dir = Path(args.split_dir)
            pid_to_npz = {f.stem.replace("_wvf_3dacg", ""): f for f in all_npz}
            def _load_split(name):
                pids = (split_dir / f"{name}.txt").read_text().split()
                files = [pid_to_npz[p] for p in pids if p in pid_to_npz]
                if is_main(rank):
                    print(f"  {name}: {len(files)}/{len(pids)} PIDs have valid NPZ")
                return files
            train_npz = _load_split("train")
            val_npz   = _load_split("val")
        else:
            n_val   = max(1, int(len(all_npz) * args.val_frac))
            rng     = np.random.default_rng(args.seed)
            val_idx = set(rng.choice(len(all_npz), n_val, replace=False).tolist())
            train_npz = [f for i, f in enumerate(all_npz) if i not in val_idx]
            val_npz   = [f for i, f in enumerate(all_npz) if i in val_idx]
        if is_main(rank):
            print(f"Split: {len(train_npz)} train probes / {len(val_npz)} val probes")

        class FilteredRealDataset(RealProbeDataset):
            def __init__(self, files, label2idx, augment, return_bregma=False,
                         channels_pqt=None, multichan_wvf=False,
                         wvf_aug_shift=2, wvf_aug_dropout=0.075, wvf_aug_noise=0.02,
                         features_pqt=None, feature_cols=None,
                         feature_mean=None, feature_std=None,
                         drop_root=False):
                self.npz_files = files
                self.label2idx = label2idx
                self.augment   = augment
                self.return_bregma = return_bregma
                self.use_soft_labels = False
                self.merfish_level = None
                self.merfish_pca = None
                self.ba = None
                # Latent lookups unused here; match RealProbeDataset defaults so
                # the inherited __getitem__ takes the raw-waveform path.
                self.lat_map = None
                self.wvf_lat_all = None
                self.acg_lat_all = None
                self.multichan_wvf = multichan_wvf
                self.wvf_aug_shift = wvf_aug_shift
                self.wvf_aug_dropout = wvf_aug_dropout
                self.wvf_aug_noise = wvf_aug_noise
                self.drop_root = drop_root
                from iblatlas.regions import BrainRegions
                self.br = BrainRegions()
                self.target_loc = None
                if channels_pqt is not None:
                    import pandas as pd
                    ch_df = pd.read_parquet(channels_pqt, columns=["x_target", "y_target", "z_target"])
                    self.target_loc = {}
                    for pid, grp in ch_df.groupby(level="pid"):
                        coords = grp[["x_target", "y_target", "z_target"]].values.astype(np.float32) * 1e3
                        self.target_loc[pid] = coords
                self.channel_features = load_channel_features(
                    features_pqt, feature_cols, feature_mean, feature_std)
                self.n_channel_features = (
                    len(feature_cols) if self.channel_features is not None else 0
                )

        _ch_pqt = args.channels_pqt if args.use_target_loc else None

        # Per-channel voltage features: compute (or load) train-set z-score stats
        feature_cols = feat_mean = feat_std = None
        if args.use_channel_features:
            if args.features_pqt is None:
                raise ValueError("--features_pqt required when --use_channel_features is set")
            import ephys_atlas.features as _ea_feats
            from spike_ephys.config import FEATURE_LIST as _DEFAULT_FL
            fl = (args.feature_list.split(",") if args.feature_list
                  else list(_DEFAULT_FL))
            feature_cols = sorted(_ea_feats.voltage_features_set(fl))
            stats_path = out_dir / "channel_feat_stats.npz"
            train_pids = [f.stem.replace("_wvf_3dacg", "") for f in train_npz]
            if stats_path.exists():
                d = np.load(stats_path, allow_pickle=False)
                if list(d["feature_cols"]) != list(feature_cols):
                    raise ValueError(
                        f"channel_feat_stats.npz feature_cols mismatch:\n"
                        f"  saved: {list(d['feature_cols'])}\n  asked: {list(feature_cols)}")
                feat_mean, feat_std = d["mean"], d["std"]
                if is_main(rank):
                    print(f"Loaded channel-feat stats from {stats_path} (F={len(feature_cols)})")
            else:
                if is_main(rank):
                    print(f"Computing channel-feat stats on {len(train_pids)} train PIDs ...")
                feat_mean, feat_std = compute_channel_feature_stats(
                    args.features_pqt, feature_cols, train_pids)
                if is_main(rank):
                    np.savez(stats_path, mean=feat_mean, std=feat_std,
                             feature_cols=np.array(feature_cols))
                    print(f"  saved → {stats_path}")
                if dist.is_initialized():
                    dist.barrier()

        train_real = FilteredRealDataset(train_npz, label2idx, augment=True,
                                         return_bregma=args.use_target_loc,
                                         channels_pqt=_ch_pqt,
                                         multichan_wvf=args.multichan_wvf,
                                         wvf_aug_shift=args.wvf_aug_shift,
                                         wvf_aug_dropout=args.wvf_aug_dropout,
                                         wvf_aug_noise=args.wvf_aug_noise,
                                         features_pqt=args.features_pqt if args.use_channel_features else None,
                                         feature_cols=feature_cols,
                                         feature_mean=feat_mean,
                                         feature_std=feat_std,
                                         drop_root=args.exclude_root)
        val_real   = FilteredRealDataset(val_npz,   label2idx, augment=False,
                                         return_bregma=args.use_target_loc,
                                         channels_pqt=_ch_pqt,
                                         multichan_wvf=args.multichan_wvf,
                                         features_pqt=args.features_pqt if args.use_channel_features else None,
                                         feature_cols=feature_cols,
                                         feature_mean=feat_mean,
                                         feature_std=feat_std,
                                         drop_root=args.exclude_root)

        need_atlas = args.use_soft_labels or args.merfish_level
        _ba = None
        if need_atlas:
            from iblatlas.atlas import AllenAtlas
            _ba = AllenAtlas(25)

        if args.use_soft_labels:
            train_real.use_soft_labels = True
            val_real.use_soft_labels = True
            train_real.ba = _ba
            val_real.ba = _ba
            if is_main(rank):
                print("Soft labels enabled (atlas probability targets)")

        if args.merfish_level:
            train_real.merfish_level = args.merfish_level
            val_real.merfish_level = args.merfish_level
            train_real.ba = _ba
            val_real.ba = _ba

        if args.p_sim > 0:
            sim_ds = SimulatedProbeDataset(args.npz_dir, label2idx,
                                           r_mm=args.sim_r_mm,
                                           n_samples=args.n_sim,
                                           augment=True,
                                           files=train_npz,
                                           use_soft_labels=args.use_soft_labels,
                                           return_bregma=args.use_target_loc,
                                           merfish_level=args.merfish_level,
                                           channels_pqt=_ch_pqt,
                                           multichan_wvf=args.multichan_wvf,
                                           wvf_aug_shift=args.wvf_aug_shift,
                                           wvf_aug_dropout=args.wvf_aug_dropout,
                                           wvf_aug_noise=args.wvf_aug_noise,
                                           drop_root=args.exclude_root)
            train_ds = MixedDataset(train_real, sim_ds,
                                    p_sim=args.p_sim,
                                    total_samples=args.n_sim)
        else:
            if is_main(rank):
                print("p_sim=0 → skipping SimulatedProbeDataset; one epoch = one pass over real probes")
            train_ds = train_real

        train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
        val_sampler   = DistributedSampler(val_real, shuffle=False) if world_size > 1 else None

        train_loader = DataLoader(train_ds, batch_size=1,
                                  shuffle=(train_sampler is None),
                                  sampler=train_sampler,
                                  collate_fn=collate_single, num_workers=4)
        val_loader   = DataLoader(val_real, batch_size=1,
                                  shuffle=False,
                                  sampler=val_sampler,
                                  collate_fn=collate_single, num_workers=4)

    # ── Class weights (inverse frequency) ────────────────────────────────────
    if is_main(rank):
        print("Computing class weights from training data …")
    from iblatlas.regions import BrainRegions
    _br = BrainRegions()
    class_counts = np.zeros(n_classes, dtype=np.float64)
    def _add_counts(acronyms):
        if args.exclude_root:
            cosmos = _br.acronym2acronym(np.asarray(acronyms).astype(str), mapping="Cosmos")
            acronyms = np.asarray(acronyms)[cosmos != "root"]
        labs = acronym_to_cosmos_idx(np.asarray(acronyms), label2idx, _br)
        for lab in labs:
            class_counts[lab] += 1
    if use_cell_agg:
        for pid in train_real.probe_pids:
            indices = train_real.pid_to_indices[pid]
            _add_counts(train_real.acronyms[indices])
    else:
        for f in train_npz:
            d = np.load(f, allow_pickle=True)
            _add_counts(d["acronym"])
    # inverse-frequency: weight_i = total / (n_classes * count_i)
    total_neurons = class_counts.sum()
    class_weights = total_neurons / (n_classes * np.maximum(class_counts, 1))
    class_weights = torch.from_numpy(class_weights).float().to(device)
    if is_main(rank):
        idx2label = {v: k for k, v in label2idx.items()}
        for i in range(n_classes):
            print(f"  {idx2label[i]:<12} {int(class_counts[i]):>7,} neurons  weight={class_weights[i]:.2f}")

    # ── MERFISH head size ──────────────────────────────────────────────────
    if args.merfish_only and not args.merfish_level:
        args.merfish_level = "class"  # default to class level
        if is_main(rank):
            print("merfish_only: defaulting merfish_level to 'class'")
    n_merfish = 0
    merfish_pca = None
    if args.merfish_level:
        from spike_ephys.pt_segmentation.dataset import _get_merfish_volume
        _, n_merfish = _get_merfish_volume(args.merfish_level)
        if is_main(rank):
            print(f"MERFISH head: {args.merfish_level} level → {n_merfish} types (weight={args.merfish_weight})")
        if args.merfish_pca > 0:
            from spike_ephys.pt_segmentation.dataset import fit_merfish_pca
            merfish_pca = fit_merfish_pca(args.merfish_level, args.merfish_pca)
            n_merfish = args.merfish_pca
            if is_main(rank):
                evr = merfish_pca.explained_variance_ratio_
                print(f"MERFISH PCA: {args.merfish_pca} components, explained var = {evr.sum():.3f}")
                np.savez(out_dir / "merfish_pca.npz",
                         mean=merfish_pca.mean_,
                         components=merfish_pca.components_,
                         explained_variance_ratio=evr)

    # Pass PCA to datasets (must be after merfish_pca is defined)
    if merfish_pca is not None:
        train_real.merfish_pca = merfish_pca
        val_real.merfish_pca = merfish_pca
        # Transform SimDS pre-computed labels in-place (only for NPZ path)
        if not use_cell_agg and sim_ds.merfish_labels is not None:
            sim_ds.merfish_labels = merfish_pca.transform(
                sim_ds.merfish_labels).astype(np.float32)

    # ── Model ────────────────────────────────────────────────────────────────
    model = NeuronSegmenter(n_classes=n_classes, wvf_only=args.wvf_only,
                            nemo_ckpt=args.nemo_ckpt,
                            freeze_nemo=args.freeze_nemo,
                            feat_dim=args.feat_dim,
                            use_target_loc=args.use_target_loc,
                            normalize_loc=args.normalize_loc,
                            n_merfish=n_merfish,
                            merfish_only=args.merfish_only,
                            feature_type=args.feature_type,
                            multichan_wvf=args.multichan_wvf,
                            wvf_n_channels=args.wvf_n_channels,
                            multichan_initial_conv=args.multichan_initial_conv,
                            multichan_hidden=tuple(int(x) for x in args.multichan_hidden.split(",")),
                            exclude_stlfp=args.exclude_stlfp,
                            use_channel_features=args.use_channel_features,
                            n_channel_features=(len(feature_cols) if args.use_channel_features else 0),
                            ch_feat_hidden=args.ch_feat_hidden,
                            share_planes=args.share_planes,
                            nsamples=[int(x) for x in args.nsample.split(",")],
                            planes=[int(x) for x in args.planes.split(",")],
                            wvf_encoder=args.wvf_encoder,
                            acg_encoder=args.acg_encoder,
                            wvf_latent_dim=args.wvf_latent_dim,
                            acg_latent_dim=args.acg_latent_dim,
                            latent_hidden=args.latent_hidden,
                            latent_dropout=args.latent_dropout,
                            mlp_classifier=args.mlp_classifier).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    if is_main(rank):
        raw_model = model.module if world_size > 1 else model
        total_params = sum(p.numel() for p in raw_model.parameters())
        print(f"Model parameters: {total_params:,}  (GPUs: {world_size})")

    criterion     = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    criterion_val = nn.CrossEntropyLoss(label_smoothing=0.1)   # unweighted for stable val loss
    optimiser = torch.optim.AdamW(model.parameters(),
                                  lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimiser, T_max=args.epochs)

    start_epoch = 0
    best_miou   = 0.0
    best_metric = -float('inf')   # tracks args.metric (max)
    best_loss   = float('inf')
    no_improve  = 0               # epochs since last best_metric

    # Root index for macro_f1_no_root / miou_no_root computation
    root_idx = label2idx.get("root", None)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        raw_model = model.module if world_size > 1 else model
        raw_model.load_state_dict(ckpt["model"])
        optimiser.load_state_dict(ckpt["optimiser"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = ckpt["epoch"] + 1
        best_miou   = ckpt.get("best_miou", 0.0)
        best_metric = ckpt.get("best_metric", best_miou)
        best_loss   = ckpt.get("best_loss", float('inf'))
        if is_main(rank):
            print(f"Resumed from epoch {start_epoch}")

    # ── Training loop ────────────────────────────────────────────────────────
    log_path = out_dir / "train_log.csv"
    log_file = None
    if is_main(rank):
        write_header = not log_path.exists() or log_path.stat().st_size == 0 or start_epoch == 0
        log_file = open(log_path, "a")
        if write_header:
            log_file.write("epoch,train_loss,train_acc,train_miou,train_f1,val_loss,val_acc,val_miou,val_f1,lr\n")

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        _pca_flag = args.merfish_pca > 0
        _epoch_kw = dict(use_soft_labels=args.use_soft_labels,
                         class_weights=class_weights,
                         use_target_loc=args.use_target_loc,
                         n_merfish=n_merfish, merfish_weight=args.merfish_weight,
                         merfish_only=args.merfish_only, use_merfish_pca=_pca_flag,
                         feature_type=args.feature_type,
                         use_channel_features=args.use_channel_features,
                         root_idx=root_idx)
        tr = run_epoch(model, train_loader, criterion,     optimiser, device,
                       n_classes, rank, **_epoch_kw)
        va = run_epoch(model, val_loader,   criterion_val, None,      device,
                       n_classes, rank, **_epoch_kw)
        scheduler.step()

        early_stop = False
        if is_main(rank):
            lr_now = scheduler.get_last_lr()[0]
            print(f"[{epoch+1:03d}/{args.epochs}]  "
                  f"train loss={tr['loss']:.4f} acc={tr['acc']:.4f} mIoU={tr['miou']:.4f} F1={tr['macro_f1']:.4f}  |  "
                  f"val   loss={va['loss']:.4f} acc={va['acc']:.4f} mIoU={va['miou']:.4f} F1={va['macro_f1']:.4f}  "
                  f"F1nr={va['macro_f1_no_root']:.4f}  lr={lr_now:.2e}")
            log_file.write(f"{epoch+1},{tr['loss']:.6f},{tr['acc']:.6f},{tr['miou']:.6f},{tr['macro_f1']:.6f},"
                           f"{va['loss']:.6f},{va['acc']:.6f},{va['miou']:.6f},{va['macro_f1']:.6f},{lr_now:.2e}\n")
            log_file.flush()

            raw_model = model.module if world_size > 1 else model
            ckpt = {"epoch": epoch, "model": raw_model.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_miou": best_miou,
                    "best_metric": best_metric,
                    "metric_name": args.metric}
            # Atomic save: torch.save's zip writer races on NFS under DDP
            # (inline_container.cc:659 "unexpected pos"). Write to .tmp then rename.
            _last_path = out_dir / "last_model.pth"
            _last_tmp = _last_path.with_suffix(".pth.tmp")
            torch.save(ckpt, _last_tmp)
            os.replace(_last_tmp, _last_path)

            improved = False
            if args.merfish_only:
                if va["loss"] < best_loss:
                    best_loss = va["loss"]
                    ckpt["best_loss"] = best_loss
                    _best_path = out_dir / "best_model.pth"
                    _best_tmp = _best_path.with_suffix(".pth.tmp")
                    torch.save(ckpt, _best_tmp)
                    os.replace(_best_tmp, _best_path)
                    print(f"  ↑ New best val loss = {best_loss:.4f}")
                    improved = True
            else:
                # Track best by --metric (default miou for backward compat).
                cur = va[args.metric]
                if cur > best_metric:
                    best_metric = cur
                    ckpt["best_metric"] = best_metric
                    if args.metric == "miou":
                        best_miou = cur
                        ckpt["best_miou"] = best_miou
                    _best_path = out_dir / "best_model.pth"
                    _best_tmp = _best_path.with_suffix(".pth.tmp")
                    torch.save(ckpt, _best_tmp)
                    os.replace(_best_tmp, _best_path)
                    print(f"  ↑ New best {args.metric} = {best_metric:.4f}")
                    improved = True
                # Always update best_miou tracker (for log-summary back-compat).
                if va["miou"] > best_miou:
                    best_miou = va["miou"]

            no_improve = 0 if improved else no_improve + 1

            # Trial-state JSON for Optuna driver (write atomically).
            if args.optuna_trial_state_file:
                state_path = Path(args.optuna_trial_state_file)
                state_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
                payload = {
                    "epoch": epoch + 1,
                    "miou": va["miou"],
                    "miou_no_root": va["miou_no_root"],
                    "macro_f1": va["macro_f1"],
                    "macro_f1_no_root": va["macro_f1_no_root"],
                    "val_loss": va["loss"],
                    "best_metric": best_metric,
                    "metric_name": args.metric,
                    "no_improve": no_improve,
                }
                tmp_path.write_text(json.dumps(payload))
                tmp_path.replace(state_path)
                # Wrapper signals prune by writing <state_file>.prune sentinel.
                prune_path = state_path.with_suffix(state_path.suffix + ".prune")
                if prune_path.exists():
                    print(f"  [optuna] prune signal received, exiting with code 42")
                    if log_file is not None:
                        log_file.close()
                    sys.exit(42)

            # Early stopping (after writing trial-state so the wrapper sees the last epoch).
            if args.patience > 0 and no_improve >= args.patience:
                print(f"  [early-stop] no improvement on {args.metric} for "
                      f"{args.patience} epochs (best={best_metric:.4f})")
                early_stop = True

        # Broadcast early-stop decision to all ranks
        if dist.is_initialized():
            stop_t = torch.tensor([1 if early_stop else 0], dtype=torch.int, device=device)
            dist.broadcast(stop_t, src=0)
            early_stop = bool(stop_t.item())
        if early_stop:
            break

    if log_file is not None:
        log_file.close()

    # ── Test set evaluation (single-GPU, after DDP cleanup) ────────────
    cleanup_ddp()

    if is_main(rank) and args.split_dir:
        # Build test dataset
        if use_cell_agg:
            test_pids = _load_split_pids("test")
            _have_test = bool(test_pids)
        else:
            test_npz = _load_split("test")
            _have_test = bool(test_npz)

        if _have_test:
            if use_cell_agg:
                print(f"\n{'='*60}")
                print(f"Test set evaluation ({len(test_pids)} probes, {args.feature_type})")
                print(f"{'='*60}")
                if args.feature_type == "target_only":
                    test_real = TargetOnlyDataset(
                        pqt_path, label2idx, augment=False,
                        pids=test_pids, channels_pqt=_ch_pqt)
                elif args.feature_type == "all":
                    test_real = CombinedDataset(
                        pqt_path, args.npz_dir, agg_dir / "good_stlfp.npy",
                        agg_dir / "good_stpc.npy", label2idx,
                        augment=False, return_bregma=True, pids=test_pids,
                        channels_pqt=_ch_pqt,
                        latent_npz=args.latent_npz)
                else:
                    test_real = CellAggregateDataset(
                        pqt_path, feat_file, args.feature_type, label2idx,
                        augment=False, return_bregma=True, pids=test_pids,
                        channels_pqt=_ch_pqt)
            else:
                print(f"\n{'='*60}")
                print(f"Test set evaluation ({len(test_npz)} probes)")
                print(f"{'='*60}")
                test_real = FilteredRealDataset(test_npz, label2idx, augment=False,
                                               return_bregma=True,
                                               channels_pqt=_ch_pqt,
                                               multichan_wvf=args.multichan_wvf,
                                               features_pqt=args.features_pqt if args.use_channel_features else None,
                                               feature_cols=feature_cols,
                                               feature_mean=feat_mean,
                                               feature_std=feat_std,
                                               drop_root=args.exclude_root)
            if args.use_soft_labels:
                test_real.use_soft_labels = True
                test_real.ba = _ba if '_ba' in dir() else AllenAtlas(25)
            if args.merfish_level:
                test_real.merfish_level = args.merfish_level
                if test_real.ba is None:
                    test_real.ba = _ba if '_ba' in dir() else AllenAtlas(25)
                if merfish_pca is not None:
                    test_real.merfish_pca = merfish_pca
            test_loader = DataLoader(test_real, batch_size=1, shuffle=False,
                                     collate_fn=collate_single, num_workers=4)

            # Unwrap DDP and load best model on rank 0 only
            raw_model = model.module if world_size > 1 else model
            best_ckpt = torch.load(out_dir / "best_model.pth", map_location=device)
            raw_model.load_state_dict(best_ckpt["model"])
            model = raw_model  # use unwrapped model for test inference
            if args.merfish_only:
                print(f"Loaded best model from epoch {best_ckpt['epoch']+1} (val loss={best_ckpt.get('best_loss', '?')})")
            else:
                print(f"Loaded best model from epoch {best_ckpt['epoch']+1} (val mIoU={best_ckpt['best_miou']:.4f})")

            te = run_epoch(model, test_loader, criterion_val, None, device,
                           n_classes, rank, **_epoch_kw)
            print(f"Test: loss={te['loss']:.4f}  acc={te['acc']:.4f}  "
                  f"mIoU={te['miou']:.4f}  F1={te['macro_f1']:.4f}")

            if not args.merfish_only:
                # Per-class breakdown + per-neuron predictions
                idx2label = {v: k for k, v in label2idx.items()}
                inter_sum = np.zeros(n_classes)
                union_sum = np.zeros(n_classes)
                pred_sum  = np.zeros(n_classes)
                tgt_sum   = np.zeros(n_classes)
                all_pids   = []
                all_xyz    = []
                all_labels = []
                all_preds  = []
                all_probs  = []
                model.eval()
                with torch.no_grad():
                    for probe_i, batch in enumerate(test_loader):
                        stlfp_t = stpc_t = signal_1d = None
                        if args.feature_type == "target_only":
                            p, labels = batch[0], batch[1]
                            wvf = acg = None
                        elif args.feature_type == "all":
                            p, wvf, acg = batch[0], batch[1], batch[2]
                            stlfp_t, stpc_t, labels = batch[3], batch[4], batch[5]
                        elif args.feature_type in ("stlfp", "stpc"):
                            p, signal_1d, labels = batch[0], batch[1], batch[2]
                            wvf = acg = None
                        else:
                            p, wvf, acg, labels = batch[0], batch[1], batch[2], batch[3]
                        ch_feat = batch[-1] if args.use_channel_features else None
                        bregma = batch[-2 if args.use_channel_features else -1]
                        if p.shape[0] < 4:
                            continue
                        p      = p.to(device)
                        labels = labels.to(device)
                        if wvf is not None:
                            wvf = wvf.to(device)
                        if acg is not None:
                            acg = acg.to(device)
                        if signal_1d is not None:
                            signal_1d = signal_1d.to(device)
                        if stlfp_t is not None:
                            stlfp_t = stlfp_t.to(device)
                        if stpc_t is not None:
                            stpc_t = stpc_t.to(device)
                        bregma_dev = bregma.to(device) if args.use_target_loc else None
                        ch_feat_dev = ch_feat.to(device) if ch_feat is not None else None
                        try:
                            out = model(p, wvf=wvf, acg=acg,
                                        signal_1d=signal_1d,
                                        stlfp=stlfp_t, stpc=stpc_t,
                                        target_loc=bregma_dev,
                                        channel_features=ch_feat_dev)
                            logits = out[0] if isinstance(out, tuple) else out
                        except RuntimeError:
                            continue

                        probs = torch.softmax(logits, dim=-1)
                        pred  = logits.argmax(dim=-1)

                        inter, union, tgt_hist = intersection_and_union(
                            pred.cpu().numpy(), labels.cpu().numpy(), n_classes)
                        pred_hist = np.histogram(pred.cpu().numpy().reshape(-1),
                                                 bins=np.arange(n_classes + 1))[0]
                        inter_sum += inter
                        union_sum += union
                        pred_sum  += pred_hist
                        tgt_sum   += tgt_hist

                        # Get PID
                        if use_cell_agg:
                            pid = test_real.probe_pids[probe_i]
                        else:
                            pid = test_npz[probe_i].stem.replace("_wvf_3dacg", "")
                        n_neurons = p.shape[0]
                        all_pids.extend([pid] * n_neurons)
                        all_xyz.append(bregma.cpu().numpy())
                        all_labels.append(labels.cpu().numpy())
                        all_preds.append(pred.cpu().numpy())
                        all_probs.append(probs.cpu().numpy())

                iou_per_class = inter_sum / (union_sum + 1e-8)
                prec_per_class = inter_sum / (pred_sum + 1e-8)
                rec_per_class  = inter_sum / (tgt_sum + 1e-8)
                f1_per_class   = 2 * prec_per_class * rec_per_class / (prec_per_class + rec_per_class + 1e-8)

                print(f"\n{'Region':<16} {'IoU':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'Support':>10}")
                print("-" * 62)
                test_results = {}
                for i in range(n_classes):
                    name = idx2label.get(i, f"class_{i}")
                    support = int(tgt_sum[i])
                    if support > 0:
                        print(f"{name:<16} {iou_per_class[i]:>8.4f} {f1_per_class[i]:>8.4f} "
                              f"{prec_per_class[i]:>8.4f} {rec_per_class[i]:>8.4f} {support:>10,}")
                    test_results[name] = {
                        "iou": float(iou_per_class[i]),
                        "f1": float(f1_per_class[i]),
                        "precision": float(prec_per_class[i]),
                        "recall": float(rec_per_class[i]),
                        "support": support,
                    }
                print("-" * 62)
                print(f"{'MACRO':<16} {te['miou']:>8.4f} {te['macro_f1']:>8.4f}")

                # Save per-neuron predictions for visualization
                all_xyz    = np.concatenate(all_xyz,    axis=0)
                all_labels = np.concatenate(all_labels, axis=0)
                all_preds  = np.concatenate(all_preds,  axis=0)
                all_probs  = np.concatenate(all_probs,  axis=0)
                class_names = [idx2label.get(i, f"class_{i}") for i in range(n_classes)]

                np.savez_compressed(
                    out_dir / "test_predictions.npz",
                    pids=np.array(all_pids),
                    xyz=all_xyz,
                    true_labels=all_labels,
                    pred_labels=all_preds,
                    probs=all_probs,
                    class_names=np.array(class_names),
                )
                print(f"Per-neuron predictions saved to {out_dir / 'test_predictions.npz'}")
                print(f"  Shape: {all_probs.shape[0]} neurons, {n_classes} classes")

            # Save test metrics
            if args.merfish_only:
                test_metrics = {
                    "overall": {"loss": te["loss"]},
                    "best_epoch": best_ckpt["epoch"] + 1,
                }
            else:
                test_metrics = {
                    "overall": {"loss": te["loss"], "acc": te["acc"],
                                "miou": te["miou"], "macro_f1": te["macro_f1"]},
                    "per_class": test_results,
                    "best_epoch": best_ckpt["epoch"] + 1,
                }
            with open(out_dir / "test_metrics.json", "w") as f:
                json.dump(test_metrics, f, indent=2)
            print(f"Test metrics saved to {out_dir / 'test_metrics.json'}")
        else:
            print("No test probes found — skipping test evaluation.")

    if is_main(rank):
        if args.merfish_only:
            print(f"Done. Best val loss = {best_loss:.4f}")
        else:
            print(f"Done. Best val mIoU = {best_miou:.4f}")


if __name__ == "__main__":
    main()
