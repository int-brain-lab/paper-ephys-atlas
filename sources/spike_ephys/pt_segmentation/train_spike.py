"""
Training for PT-Transformer on single-spike denoised waveforms (repro-ephys).

Reuses run_epoch / soft_cross_entropy / collate_single from train.py.
One PID = one point-cloud sample; each point = one spike.

Usage (single GPU):
    python -m spike_ephys.pt_segmentation.train_spike \
        --h5_dir /work/hdd/beez/hyu12/dartsort_loc/repro_ephys \
        --split_dir /work/hdd/beez/hyu12/dartsort_loc/repro_ephys/splits \
        --channels_pqt /projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt \
        --out_dir /work/hdd/beez/hyu12/pt_seg_spike_runs/run_001

Usage (multi-GPU via torchrun):
    torchrun --nproc_per_node=4 -m spike_ephys.pt_segmentation.train_spike ...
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
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from spike_ephys.pt_segmentation.dataset import (
    build_label_mapping_from_pqt,
    acronym_to_cosmos_idx,
)
from spike_ephys.pt_segmentation.model import NeuronSegmenter
from spike_ephys.pt_segmentation.spike_dataset import SpikeProbeDataset
from spike_ephys.pt_segmentation.train import (
    cleanup_ddp, is_main,
    run_epoch, collate_single,
)


def setup_ddp():
    """Init DDP, try NCCL first then fall back to gloo (for old-driver nodes)."""
    if "RANK" not in os.environ:
        return 0, 0, 1
    backend = os.environ.get("DDP_BACKEND", "nccl")
    try:
        import torch.distributed as dist
        dist.init_process_group(backend=backend)
    except Exception as exc:
        print(f"[rank {os.environ.get('RANK')}] {backend} failed ({exc}); trying gloo")
        import torch.distributed as dist
        dist.init_process_group(backend="gloo")
    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--h5_dir", required=True)
    p.add_argument("--split_dir", required=True)
    p.add_argument("--channels_pqt", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--good_clusters_pqt", default=None,
                   help="Optional clusters pqt for Cosmos label mapping; "
                        "if None, use channels.pqt acronyms.")
    p.add_argument("--K", type=int, default=8000,
                   help="Spikes per probe per training step")
    p.add_argument("--K_eval", type=int, default=20000,
                   help="Spikes per probe for eval")
    p.add_argument("--min_amp", type=float, default=0.0,
                   help="Minimum denoised ptp (z-score units) for spike inclusion")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", default=None)
    p.add_argument("--use_soft_labels", action="store_true")
    p.add_argument("--feat_dim", type=int, default=32)
    p.add_argument("--multichan_hidden", default="1024,512")
    p.add_argument("--multichan_initial_conv", action="store_true")
    p.add_argument("--no_target_loc", action="store_true",
                   help="Disable target_loc input feature")
    p.add_argument("--peak_channel_only", action="store_true",
                   help="Use only peak-channel waveform (1 channel) instead of 40")
    p.add_argument("--warmup_epochs", type=int, default=0,
                   help="Linear LR warmup epochs before cosine decay (default 0)")
    return p.parse_args()


def _build_label_mapping(channels_pqt: str) -> dict[str, int]:
    """Cosmos label mapping from channels.pqt acronym column."""
    import pandas as pd
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    df = pd.read_parquet(channels_pqt, columns=["acronym"])
    acronyms = df["acronym"].values.astype(str)
    cosmos = br.acronym2acronym(acronyms, mapping="Cosmos")
    cosmos_set = set(cosmos.tolist())
    cosmos_set.discard("void")
    cosmos_set.discard("")
    return {lab: i for i, lab in enumerate(sorted(cosmos_set))}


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
    if label_path.exists():
        label2idx = json.loads(label_path.read_text())
        if is_main(rank):
            print(f"Loaded {len(label2idx)} Cosmos labels from {label_path}")
    else:
        if args.good_clusters_pqt:
            label2idx = build_label_mapping_from_pqt(args.good_clusters_pqt)
        else:
            label2idx = _build_label_mapping(args.channels_pqt)
        if is_main(rank):
            label_path.write_text(json.dumps(label2idx, indent=2))
            print(f"  {len(label2idx)} regions → {label_path}")
    n_classes = len(label2idx)

    # ── Atlas (soft labels / hard lookup) ────────────────────────────────────
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    # ── Load split PIDs ──────────────────────────────────────────────────────
    split_dir = Path(args.split_dir)
    def _load_split(name: str) -> list[str]:
        return (split_dir / f"{name}.txt").read_text().split()

    train_pids = _load_split("train")
    val_pids = _load_split("val")
    test_pids = _load_split("test")
    if is_main(rank):
        print(f"Split: {len(train_pids)} train / {len(val_pids)} val / {len(test_pids)} test")

    # ── Datasets ─────────────────────────────────────────────────────────────
    train_ds = SpikeProbeDataset(
        h5_dir=args.h5_dir, pids=train_pids, label2idx=label2idx,
        channels_pqt=args.channels_pqt, n_spikes=args.K, augment=True,
        use_soft_labels=args.use_soft_labels, return_bregma=True, min_amp=args.min_amp, peak_channel_only=args.peak_channel_only, seed=args.seed + rank,
    )
    val_ds = SpikeProbeDataset(
        h5_dir=args.h5_dir, pids=val_pids, label2idx=label2idx,
        channels_pqt=args.channels_pqt, n_spikes=args.K_eval, augment=False,
        use_soft_labels=args.use_soft_labels, return_bregma=True, peak_channel_only=args.peak_channel_only, seed=args.seed + rank + 1000,
    )
    test_ds = SpikeProbeDataset(
        h5_dir=args.h5_dir, pids=test_pids, label2idx=label2idx,
        channels_pqt=args.channels_pqt, n_spikes=args.K_eval, augment=False,
        use_soft_labels=args.use_soft_labels, return_bregma=True, peak_channel_only=args.peak_channel_only, seed=args.seed + rank + 2000,
    )
    for ds in (train_ds, val_ds, test_ds):
        ds.ba = ba

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None

    train_loader = DataLoader(train_ds, batch_size=1,
                              shuffle=(train_sampler is None),
                              sampler=train_sampler,
                              collate_fn=collate_single, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            sampler=val_sampler,
                            collate_fn=collate_single, num_workers=2)

    # ── Class weights (inverse freq, spike-level counts) ─────────────────────
    if is_main(rank):
        print("Computing class weights (spike-level) …")
    from iblatlas.regions import BrainRegions
    _br = BrainRegions()
    import h5py
    class_counts = np.zeros(n_classes, dtype=np.float64)
    for pid in train_pids:
        try:
            train_ds._prepare_cluster_arrays(pid)
        except Exception as exc:
            if is_main(rank):
                print(f"  skip {pid[:8]}: {exc}")
            continue
        cid_to_row = train_ds._cid_to_row[pid]
        cluster_hard = train_ds._cluster_hard_labels[pid]   # (n_clusters,) int64
        # Spike-level: count each spike's cluster's label
        with h5py.File(train_ds.h5_dir / f"{pid}.h5", "r") as f:
            spike_cids = f["cluster_ids"][:]
        # Filter out spikes whose cluster_id is not in cluster_ids_unique (defensive)
        rows = []
        n_drop = 0
        for c in spike_cids:
            r = cid_to_row.get(int(c))
            if r is None or r >= len(cluster_hard):
                n_drop += 1
                continue
            rows.append(r)
        if is_main(rank) and n_drop:
            print(f"  {pid[:8]}: dropped {n_drop}/{len(spike_cids)} spikes (unknown cid)")
        rows = np.array(rows, dtype=np.int64)
        if rows.size == 0:
            continue
        spike_labels = cluster_hard[rows]
        for lab in spike_labels:
            class_counts[int(lab)] += 1
    total = max(1.0, class_counts.sum())
    class_weights = total / (n_classes * np.maximum(class_counts, 1))
    # Cap weights to avoid blowing up gradients via absent classes leaking
    # probability mass through soft labels.
    MAX_W = 10.0
    class_weights = np.minimum(class_weights, MAX_W)
    # Zero out absent classes so they don't contribute at all
    class_weights[class_counts == 0] = 0.0
    class_weights_t = torch.from_numpy(class_weights).float().to(device)
    if is_main(rank):
        idx2label = {v: k for k, v in label2idx.items()}
        for i in range(n_classes):
            print(f"  {idx2label[i]:<12} {int(class_counts[i]):>6}  weight={class_weights[i]:.2f}")

    # ── Model ────────────────────────────────────────────────────────────────
    use_target_loc = not args.no_target_loc
    model = NeuronSegmenter(
        n_classes=n_classes,
        wvf_T=121,
        wvf_only=True,
        feat_dim=args.feat_dim,
        use_target_loc=use_target_loc,
        normalize_loc=True,
        feature_type="wvf_acg",
        multichan_wvf=True,
        wvf_n_channels=(1 if args.peak_channel_only else 40),
        multichan_initial_conv=args.multichan_initial_conv,
        multichan_hidden=tuple(int(x) for x in args.multichan_hidden.split(",")),
    ).to(device)

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    if is_main(rank):
        raw = model.module if world_size > 1 else model
        print(f"Model params: {sum(p.numel() for p in raw.parameters()):,}  GPUs={world_size}")

    criterion = nn.CrossEntropyLoss(weight=class_weights_t, label_smoothing=0.1)
    criterion_val = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    # Linear warmup for `warmup_epochs`, then cosine decay over the rest.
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
        write_header = not log_path.exists() or log_path.stat().st_size == 0 or start_epoch == 0
        log_file = open(log_path, "a")
        if write_header:
            log_file.write("epoch,train_loss,train_acc,train_miou,train_f1,"
                           "val_loss,val_acc,val_miou,val_f1,lr\n")

    kw = dict(use_soft_labels=args.use_soft_labels,
              class_weights=class_weights_t,
              use_target_loc=use_target_loc,
              n_merfish=0, merfish_weight=0.0,
              merfish_only=False, use_merfish_pca=False,
              feature_type="wvf_acg")

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        tr = run_epoch(model, train_loader, criterion, optimiser, device, n_classes, rank, **kw)
        va = run_epoch(model, val_loader, criterion_val, None, device, n_classes, rank, **kw)
        scheduler.step()
        if is_main(rank):
            lr_now = scheduler.get_last_lr()[0]
            print(f"[{epoch+1:03d}/{args.epochs}]  "
                  f"tr L={tr['loss']:.4f} acc={tr['acc']:.4f} mIoU={tr['miou']:.4f} F1={tr['macro_f1']:.4f}  | "
                  f"va L={va['loss']:.4f} acc={va['acc']:.4f} mIoU={va['miou']:.4f} F1={va['macro_f1']:.4f}  lr={lr_now:.2e}")
            log_file.write(f"{epoch+1},{tr['loss']:.6f},{tr['acc']:.6f},{tr['miou']:.6f},{tr['macro_f1']:.6f},"
                           f"{va['loss']:.6f},{va['acc']:.6f},{va['miou']:.6f},{va['macro_f1']:.6f},{lr_now:.2e}\n")
            log_file.flush()

            raw = model.module if world_size > 1 else model
            ckpt = {"epoch": epoch, "model": raw.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_miou": best_miou}
            torch.save(ckpt, out_dir / "last_model.pth")
            if va["miou"] > best_miou:
                best_miou = va["miou"]
                ckpt["best_miou"] = best_miou
                torch.save(ckpt, out_dir / "best_model.pth")
                print(f"  ↑ New best mIoU = {best_miou:.4f}")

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
                                 collate_fn=collate_single, num_workers=2)
        te = run_epoch(raw, test_loader, criterion_val, None, device, n_classes, 0, **kw)
        print(f"[TEST]  loss={te['loss']:.4f} acc={te['acc']:.4f} "
              f"mIoU={te['miou']:.4f} F1={te['macro_f1']:.4f}")
        (out_dir / "test_metrics.json").write_text(json.dumps(te, indent=2))


if __name__ == "__main__":
    main()
