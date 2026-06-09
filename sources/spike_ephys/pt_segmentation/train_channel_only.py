"""
Channel-only Point Transformer: same PT U-Net machinery as ProbeSegmenter, but
the point cloud is JUST the 384 NP1 channels (no neuron points, no wvf/ACG/stPC).

Each channel = 1 point with (probe-frame mm position) + (30 voltage features).
Targets = atlas soft labels at the channel's real bregma. Single head, single loss.

Usage (single GPU):
    python -m spike_ephys.pt_segmentation.train_channel_only \
        --channels_pqt /projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt \
        --features_pqt /projects/bdeu/hyu12/data/ephys-atlas/2026_W09/raw_ephys_features_denoised.pqt \
        --split_dir    /projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24 \
        --out_dir      /work/hdd/beez/hyu12/probe_seg_runs/chan_only_001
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
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

from spike_ephys.pt_segmentation.dataset import (
    bregma_to_soft_labels,
    load_channel_features,
    compute_channel_feature_stats,
    get_np1_geometry,
)
from spike_ephys.pt_segmentation.model import (
    PointTransformerBlock,
    _gn, _make_enc, _make_dec, interpolation,
)
from spike_ephys.pt_segmentation.train import (
    cleanup_ddp, is_main, collate_single,
    intersection_and_union, soft_cross_entropy,
)
from spike_ephys.pt_segmentation.train_probe_segmenter import VoltageChannelEncoder


# ─────────────────────────────────────────────────────────────────────────────
# ChannelPTSegmenter — PT U-Net over the channel-only point cloud.
# ─────────────────────────────────────────────────────────────────────────────

class ChannelPTSegmenter(nn.Module):
    def __init__(self,
                 n_classes: int,
                 n_channel_features: int = 30,
                 feat_dim: int = 32,
                 ch_enc_hidden: tuple[int, ...] = (512, 64),
                 ch_enc_dropout: float = 0.336,
                 ch_enc_use_bn: bool = True,
                 planes: list | None = None,
                 strides: list | None = None,
                 nsamples: list | None = None,
                 share_planes: int = 8):
        super().__init__()
        planes   = planes   or [32, 64, 128]
        strides  = strides  or [1,  4,  4 ]
        nsamples = nsamples or [8,  16, 16]

        # Channel feature encoder + projection to PT token dim
        self.voltage_ch_enc = VoltageChannelEncoder(
            in_dim=n_channel_features, out_dim=feat_dim,
            hidden_dims=tuple(ch_enc_hidden),
            dropout=ch_enc_dropout, use_batchnorm=ch_enc_use_bn,
        )
        self.ch_to_token = nn.Linear(feat_dim, planes[0])
        self.ch_gn = _gn(planes[0])

        # PT encoder/decoder (mirror NeuronSegmenter, 3 stages)
        cur = [planes[0]]
        block = PointTransformerBlock
        self.enc1 = _make_enc(cur, block, planes[0], 2, share_planes, strides[0], nsamples[0])
        self.enc2 = _make_enc(cur, block, planes[1], 3, share_planes, strides[1], nsamples[1])
        self.enc3 = _make_enc(cur, block, planes[2], 2, share_planes, strides[2], nsamples[2])
        self.dec3 = _make_dec(cur, block, planes[2], 2, share_planes, nsamples[2], is_head=True)
        cur[0] = planes[2]
        self.dec2 = _make_dec(cur, block, planes[1], 2, share_planes, nsamples[1], is_head=False)
        cur[0] = planes[1]
        self.dec1 = _make_dec(cur, block, planes[0], 2, share_planes, nsamples[0], is_head=False)

        self.cls = nn.Sequential(
            nn.Linear(planes[0], planes[0]),
            _gn(planes[0]), nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(planes[0], n_classes),
        )

    def _run_enc_stage(self, stage, p, x):
        td = stage[0]
        p, x = td(p, x)
        for blk in stage[1:]:
            x = blk(p, x)
        return p, x

    def forward(self, channel_pos: torch.Tensor,
                channel_feats: torch.Tensor) -> torch.Tensor:
        x = self.voltage_ch_enc(channel_feats.float())
        x = self.ch_gn(self.ch_to_token(x))
        p = channel_pos.float()

        p1, x1 = self._run_enc_stage(self.enc1, p, x)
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

        return self.cls(x1d)


# ─────────────────────────────────────────────────────────────────────────────
# ChannelOnlyDataset — one PID per __getitem__, returns 3 tensors.
# ─────────────────────────────────────────────────────────────────────────────

class ChannelOnlyDataset(Dataset):
    def __init__(self, pids: list[str],
                 channels_pqt: str | Path,
                 features_pqt: str | Path,
                 feature_cols: list[str],
                 feature_mean: np.ndarray,
                 feature_std: np.ndarray,
                 label2idx: dict[str, int],
                 ba=None):
        import pandas as pd
        self.label2idx = label2idx
        self.ba = ba

        # Constant NP1 channel positions (probe frame, mm, z=0)
        geom = get_np1_geometry().astype(np.float32) / 1000.0
        z = np.zeros((geom.shape[0], 1), dtype=np.float32)
        self._np1_pos = np.concatenate([geom, z], axis=1)   # (384, 3)

        # Per-pid voltage features
        self._channel_feats = load_channel_features(
            features_pqt, feature_cols, feature_mean, feature_std
        ) or {}
        self.n_channel_features = len(feature_cols)

        # Per-pid real bregma (m → mm)
        ch_df = pd.read_parquet(channels_pqt, columns=["x", "y", "z"])
        self._channel_real_loc: dict[str, np.ndarray] = {}
        for pid, grp in ch_df.groupby(level="pid"):
            self._channel_real_loc[str(pid)] = (
                grp[["x", "y", "z"]].values.astype(np.float32) * 1e3
            )

        # Drop pids with no features OR no bregma
        self.pids = [
            p for p in pids
            if p in self._channel_feats and p in self._channel_real_loc
        ]
        self._channel_soft_labels: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.pids)

    def _get_channel_soft(self, pid: str) -> np.ndarray:
        if pid in self._channel_soft_labels:
            return self._channel_soft_labels[pid]
        if self.ba is None:
            raise RuntimeError("ba (AllenAtlas) not set")
        soft = bregma_to_soft_labels(
            self._channel_real_loc[pid], self.label2idx, self.ba
        )
        self._channel_soft_labels[pid] = soft
        return soft

    def __getitem__(self, idx: int):
        pid = self.pids[idx]
        feats = self._channel_feats[pid]
        soft = self._get_channel_soft(pid)
        n_ch = min(self._np1_pos.shape[0], feats.shape[0], soft.shape[0])
        return (
            torch.from_numpy(self._np1_pos[:n_ch]),
            torch.from_numpy(feats[:n_ch].astype(np.float32)),
            torch.from_numpy(soft[:n_ch].astype(np.float32)),
        )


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
# Run loop
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch_channel(model, loader, optimiser, device, n_classes,
                      rank=0, class_weights=None):
    is_train = optimiser is not None
    model.train() if is_train else model.eval()
    total_loss = 0.0; n_valid = 0
    inter = np.zeros(n_classes); union = np.zeros(n_classes)
    pred_h = np.zeros(n_classes); tgt_h = np.zeros(n_classes)
    n_skipped = 0
    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            ch_pos, ch_feats, ch_soft = batch
            ch_pos = ch_pos.to(device); ch_feats = ch_feats.to(device); ch_soft = ch_soft.to(device)
            try:
                logits = model(ch_pos, ch_feats)
                loss = soft_cross_entropy(logits, ch_soft, class_weights)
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
            total_loss += loss.item(); n_valid += 1

            pred = logits.argmax(-1).cpu().numpy()
            tgt = ch_soft.argmax(-1).cpu().numpy()
            ii, uu, hh = intersection_and_union(pred, tgt, n_classes)
            ph = np.histogram(pred.reshape(-1), bins=np.arange(n_classes + 1))[0]
            inter += ii; union += uu; pred_h += ph; tgt_h += hh

    if n_skipped and is_main(rank):
        print(f"  [skipped {n_skipped} batches]")

    if dist.is_initialized():
        stats = torch.tensor([total_loss, n_valid], dtype=torch.float64, device=device)
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
        total_loss, n_valid = stats.tolist()
        agg = np.stack([inter, union, pred_h, tgt_h])
        agg_t = torch.from_numpy(agg).to(device)
        dist.all_reduce(agg_t, op=dist.ReduceOp.SUM)
        agg = agg_t.cpu().numpy()
        inter, union, pred_h, tgt_h = agg[0], agg[1], agg[2], agg[3]

    iou = inter / (union + 1e-8)
    miou = float(np.nanmean(iou[union > 0])) if (union > 0).any() else 0.0
    prec = inter / (pred_h + 1e-8)
    rec  = inter / (tgt_h + 1e-8)
    f1   = 2 * prec * rec / (prec + rec + 1e-8)
    present = tgt_h > 0
    macro_f1 = float(np.mean(f1[present])) if present.any() else 0.0
    return {"loss": total_loss / max(n_valid, 1), "miou": miou, "macro_f1": macro_f1}


# ─────────────────────────────────────────────────────────────────────────────
# Label mapping (from channels.pqt acronyms, like train_spike.py)
# ─────────────────────────────────────────────────────────────────────────────

def _build_label_mapping(channels_pqt: str | Path) -> dict[str, int]:
    import pandas as pd
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    df = pd.read_parquet(channels_pqt, columns=["acronym"])
    cosmos = br.acronym2acronym(df["acronym"].values.astype(str), mapping="Cosmos")
    s = set(cosmos.tolist()); s.discard("void"); s.discard("")
    return {lab: i for i, lab in enumerate(sorted(s))}


def _default_feature_cols() -> list[str]:
    import ephys_atlas.features as _eaf
    from spike_ephys.config import FEATURE_LIST
    return sorted(set(_eaf.voltage_features_set(FEATURE_LIST)) | {"cor_ratio"})


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--channels_pqt", required=True)
    p.add_argument("--features_pqt", required=True)
    p.add_argument("--split_dir", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--feature_list", default=None)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", default=None)
    p.add_argument("--feat_dim", type=int, default=32)
    p.add_argument("--planes", default="32,64,128")
    p.add_argument("--nsample", default="8,16,16")
    p.add_argument("--share_planes", type=int, default=8)
    p.add_argument("--ch_enc_hidden", default="512,64")
    p.add_argument("--ch_enc_dropout", type=float, default=0.336)
    p.add_argument("--no_ch_batchnorm", action="store_true")
    p.add_argument("--patience", type=int, default=0)
    p.add_argument("--metric", default="miou", choices=["miou", "macro_f1"])
    return p.parse_args()


def main():
    args = parse_args()
    rank, local_rank, world_size = setup_ddp()
    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    # ── Label map (channels.pqt acronyms → Cosmos idx) ──────────────────────
    label_path = out_dir / "label2idx.json"
    if label_path.exists():
        label2idx = json.loads(label_path.read_text())
    else:
        label2idx = _build_label_mapping(args.channels_pqt)
        if is_main(rank):
            label_path.write_text(json.dumps(label2idx, indent=2))
    n_classes = len(label2idx)
    if is_main(rank):
        print(f"{n_classes} Cosmos labels")

    # ── Atlas ────────────────────────────────────────────────────────────────
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    # ── Splits ───────────────────────────────────────────────────────────────
    split_dir = Path(args.split_dir)
    def _load(name): return (split_dir / f"{name}.txt").read_text().split()
    train_pids = _load("train"); val_pids = _load("val"); test_pids = _load("test")
    if is_main(rank):
        print(f"Split: {len(train_pids)} train / {len(val_pids)} val / {len(test_pids)} test")

    # ── Voltage stats (z-score on train set) ────────────────────────────────
    feature_cols = (
        [c.strip() for c in args.feature_list.split(",")] if args.feature_list
        else _default_feature_cols()
    )
    stats_path = out_dir / "channel_feat_stats.npz"
    if stats_path.exists():
        d = np.load(stats_path, allow_pickle=False)
        if list(d["feature_cols"]) != list(feature_cols):
            raise ValueError("feature_cols mismatch")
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
    common = dict(
        channels_pqt=args.channels_pqt, features_pqt=args.features_pqt,
        feature_cols=feature_cols, feature_mean=feat_mean, feature_std=feat_std,
        label2idx=label2idx, ba=ba,
    )
    train_ds = ChannelOnlyDataset(pids=train_pids, **common)
    val_ds   = ChannelOnlyDataset(pids=val_pids,   **common)
    test_ds  = ChannelOnlyDataset(pids=test_pids,  **common)
    if is_main(rank):
        print(f"[ds] {len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test probes")

    train_sampler = DistributedSampler(train_ds, shuffle=True) if world_size > 1 else None
    val_sampler = DistributedSampler(val_ds, shuffle=False) if world_size > 1 else None
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=(train_sampler is None),
                              sampler=train_sampler, collate_fn=collate_single, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, sampler=val_sampler,
                            collate_fn=collate_single, num_workers=4)

    # ── Channel class weights (soft mass on train set) ───────────────────────
    mass = np.zeros(n_classes, dtype=np.float64)
    for pid in train_ds.pids:
        s = train_ds._get_channel_soft(pid)
        mass += s.sum(axis=0)
    total = max(1.0, mass.sum())
    cw = total / (n_classes * np.maximum(mass, 1.0))
    cw = np.minimum(cw, 10.0); cw[mass == 0] = 0.0
    cw_t = torch.from_numpy(cw).float().to(device)
    if is_main(rank):
        i2l = {v: k for k, v in label2idx.items()}
        for i in range(n_classes):
            print(f"  {i2l[i]:<12} w={cw[i]:.3f}  mass={mass[i]:.0f}")

    # ── Model ────────────────────────────────────────────────────────────────
    planes   = [int(x) for x in args.planes.split(",")]
    nsamples = [int(x) for x in args.nsample.split(",")]
    ch_h     = tuple(int(x) for x in args.ch_enc_hidden.split(","))
    model = ChannelPTSegmenter(
        n_classes=n_classes, n_channel_features=len(feature_cols),
        feat_dim=args.feat_dim, planes=planes, nsamples=nsamples,
        share_planes=args.share_planes,
        ch_enc_hidden=ch_h, ch_enc_dropout=args.ch_enc_dropout,
        ch_enc_use_bn=(not args.no_ch_batchnorm),
    ).to(device)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank])
    if is_main(rank):
        raw = model.module if world_size > 1 else model
        print(f"Params: {sum(p.numel() for p in raw.parameters()):,}  GPUs={world_size}")

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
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
            log_file.write("epoch,train_loss,tr_miou,tr_f1,val_loss,va_miou,va_f1,lr\n")

    for epoch in range(start_epoch, args.epochs):
        if train_sampler is not None: train_sampler.set_epoch(epoch)
        tr = run_epoch_channel(model, train_loader, optimiser, device, n_classes, rank, cw_t)
        va = run_epoch_channel(model, val_loader,   None,      device, n_classes, rank, cw_t)
        scheduler.step()
        if is_main(rank):
            lr_now = scheduler.get_last_lr()[0]
            print(f"[{epoch+1:03d}/{args.epochs}]  "
                  f"tr L={tr['loss']:.4f} mIoU={tr['miou']:.4f} F1={tr['macro_f1']:.4f}  |  "
                  f"va L={va['loss']:.4f} mIoU={va['miou']:.4f} F1={va['macro_f1']:.4f}  lr={lr_now:.2e}")
            log_file.write(f"{epoch+1},{tr['loss']:.6f},{tr['miou']:.6f},{tr['macro_f1']:.6f},"
                           f"{va['loss']:.6f},{va['miou']:.6f},{va['macro_f1']:.6f},{lr_now:.2e}\n")
            log_file.flush()
            raw = model.module if world_size > 1 else model
            ckpt = {"epoch": epoch, "model": raw.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_metric": best_metric, "metric_name": args.metric}
            torch.save(ckpt, out_dir / "last_model.pth")
            cur = va[args.metric]
            improved = cur > best_metric
            if improved:
                best_metric = cur; ckpt["best_metric"] = best_metric
                torch.save(ckpt, out_dir / "best_model.pth")
                print(f"  ↑ New best {args.metric} = {best_metric:.4f}")
            no_improve = 0 if improved else no_improve + 1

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
        te = run_epoch_channel(raw, test_loader, None, device, n_classes, 0, cw_t)
        print(f"[TEST] L={te['loss']:.4f}  mIoU={te['miou']:.4f}  F1={te['macro_f1']:.4f}")
        (out_dir / "test_metrics.json").write_text(json.dumps(te, indent=2))


if __name__ == "__main__":
    main()
