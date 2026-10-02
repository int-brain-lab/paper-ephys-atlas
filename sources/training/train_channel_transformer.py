"""
2026-06-21 — Channel-only Transformer for probe localization.

Trains ChannelPTSegmenter using IBL ONE channel features as input.
No spike-sorted neurons required — the model classifies brain regions
per-channel from voltage statistics alone.

Inputs (per probe, one sample):
    channel_pos   (384, 3)  probe-frame position in mm [axial, lateral, 0]
    channel_feats (384, 30) z-scored voltage features

Output (per probe):
    logits  (384, n_classes)  per-channel Cosmos region class scores

Usage:
    python sources/training/train_channel_transformer.py
    python sources/training/train_channel_transformer.py --epochs 100 --out_dir ~/runs/chan_transformer
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from iblatlas.atlas import AllenAtlas
from iblatlas.regions import BrainRegions
from one.api import ONE
from torch.utils.data import DataLoader, Dataset

import neuropixel
import ephysatlas.anatomy
import ephysatlas.data
from spike_ephys.pt_segmentation.dataset import bregma_to_soft_labels
from spike_ephys.pt_segmentation.train import collate_single, intersection_and_union, soft_cross_entropy
from spike_ephys.pt_segmentation.train_channel_only import (
    ChannelPTSegmenter,
    _default_feature_cols,
    run_epoch_channel,
)

# ── Data paths ────────────────────────────────────────────────────────────────

PROJECT = "ea_active"
ROOT_FEATURES = Path.home().joinpath("data", "ephys-atlas", "features")


def load_features():
    """Return df_features, using the latest locally-available vintage.

    Falls back to downloading from ONE if no local data is found.
    """
    project_dir = ROOT_FEATURES.joinpath(PROJECT)
    # Prefer latest vintage that already has a complete agg_full on disk
    local_vintages = sorted(
        [d.name for d in project_dir.iterdir()
         if d.is_dir() and d.joinpath("agg_full", "raw_ephys_features_denoised.pqt").exists()],
        reverse=True,
    ) if project_dir.exists() else []

    if local_vintages:
        vintage = local_vintages[0]
        path_features = project_dir.joinpath(vintage, "agg_full")
        print(f"Using local vintage {vintage}")
    else:
        one = ONE(base_url="https://alyx.internationalbrainlab.org", mode="remote")
        vintage = ephysatlas.data.get_latest_label(one=one, project=PROJECT)
        path_features = project_dir.joinpath(vintage, "agg_full")
        print(f"Downloading vintage {vintage} from ONE ...")
        ephysatlas.data.download_tables(ROOT_FEATURES, label=vintage, one=one)

    brain_atlas = ephysatlas.anatomy.ClassifierAtlas()
    df = ephysatlas.data.read_features_from_disk(path_features, brain_atlas=brain_atlas, strict=False, load_denoised=True)
    print(f"Loaded {len(df):,} channels across {df.index.get_level_values('pid').nunique()} probes  [{vintage}]")
    return df


# ── Dataset ───────────────────────────────────────────────────────────────────

class ChannelFeaturesDataset(Dataset):
    """One probe insertion per sample, built directly from df_features.

    Parameters
    ----------
    pids :
        Probe IDs to include.
    df_features :
        Full features dataframe indexed by (pid, channel).
    feature_cols :
        Ordered list of voltage feature column names (length = n_features).
    feat_mean, feat_std :
        Per-feature normalization statistics (shape (n_features,)).
    label2idx :
        Mapping from Cosmos acronym to class index.
    ba :
        AllenAtlas instance used to look up soft labels.
    """

    # Fixed NP1 probe geometry: (384, 3) in mm [axial, lateral, 0]
    # h['y'] = axial depth from tip (µm), h['x'] = lateral offset (µm)
    _h = neuropixel.trace_header(version=1)
    _PROBE_POS: np.ndarray = np.column_stack([
        _h["y"].astype(np.float32) / 1000.0,
        _h["x"].astype(np.float32) / 1000.0,
        np.zeros(len(_h["x"]), dtype=np.float32),
    ])

    def __init__(
        self,
        pids: list[str],
        df_features,
        feature_cols: list[str],
        feat_mean: np.ndarray,
        feat_std: np.ndarray,
        label2idx: dict[str, int],
        ba: AllenAtlas,
    ):
        self.label2idx = label2idx
        self.ba = ba
        self.feature_cols = feature_cols
        self.feat_mean = feat_mean
        self.feat_std = feat_std

        # Pre-extract per-PID arrays and drop PIDs with missing data
        self.pids: list[str] = []
        self._feats: dict[str, np.ndarray] = {}
        self._xyz_mm: dict[str, np.ndarray] = {}  # bregma coords in mm

        all_pids_in_df = set(df_features.index.get_level_values("pid").unique())
        for pid in pids:
            if pid not in all_pids_in_df:
                continue
            grp = df_features.loc[pid]
            # Check all feature columns are present and non-null
            if not all(c in grp.columns for c in feature_cols):
                continue
            feats = grp[feature_cols].values.astype(np.float32)
            if np.isnan(feats).all():
                continue
            # x, y, z are in metres in df_features → convert to mm
            if not all(c in grp.columns for c in ("x", "y", "z")):
                continue
            xyz = grp[["x", "y", "z"]].values.astype(np.float32) * 1e3
            self._feats[pid] = feats
            self._xyz_mm[pid] = xyz
            self.pids.append(pid)

        self._soft_cache: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.pids)

    def _get_soft(self, pid: str) -> np.ndarray:
        if pid not in self._soft_cache:
            self._soft_cache[pid] = bregma_to_soft_labels(
                self._xyz_mm[pid], self.label2idx, self.ba
            )
        return self._soft_cache[pid]

    def __getitem__(self, idx: int):
        pid = self.pids[idx]
        raw = self._feats[pid]
        n_ch = min(raw.shape[0], self._PROBE_POS.shape[0])

        # Z-score normalize, replacing NaNs with 0
        feats = (raw[:n_ch] - self.feat_mean) / (self.feat_std + 1e-8)
        feats = np.nan_to_num(feats, nan=0.0).astype(np.float32)

        soft = self._get_soft(pid).astype(np.float32)[:n_ch]
        pos = self._PROBE_POS[:n_ch].copy()

        return (
            torch.from_numpy(pos),
            torch.from_numpy(feats),
            torch.from_numpy(soft),
        )


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_label2idx(df_features) -> dict[str, int]:
    """Map Cosmos acronyms present in df_features to contiguous class indices."""
    br = BrainRegions()
    acronyms = df_features["acronym"].dropna().values.astype(str)
    cosmos = br.acronym2acronym(acronyms, mapping="Cosmos")
    labels = sorted({a for a in cosmos if a not in ("void", "", "root")})
    return {lab: i for i, lab in enumerate(labels)}


def compute_stats(ds: ChannelFeaturesDataset) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean and std from all probes in the dataset."""
    n_feats = len(ds.feature_cols)
    sums = np.zeros(n_feats, dtype=np.float64)
    sq_sums = np.zeros(n_feats, dtype=np.float64)
    count = 0
    for pid in ds.pids:
        v = ds._feats[pid]
        m = ~np.isnan(v).all(axis=0)
        safe = np.where(np.isnan(v), 0.0, v)
        sums += safe.sum(axis=0)
        sq_sums += (safe ** 2).sum(axis=0)
        count += v.shape[0]
    mean = (sums / count).astype(np.float32)
    std = np.sqrt(np.maximum(sq_sums / count - mean ** 2, 0)).astype(np.float32)
    return mean, std


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_frac", type=float, default=0.1)
    p.add_argument("--test_frac", type=float, default=0.1)
    p.add_argument("--feat_dim", type=int, default=32)
    p.add_argument("--planes", default="32,64,128")
    p.add_argument("--nsample", default="8,16,16")
    p.add_argument("--share_planes", type=int, default=8)
    p.add_argument("--out_dir", type=Path,
                   default=Path.home().joinpath("runs", "channel_transformer"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device(args.device)

    # ── Load data ─────────────────────────────────────────────────────────────
    df_features = load_features()
    ba = AllenAtlas(25)

    label2idx = build_label2idx(df_features)
    n_classes = len(label2idx)
    (args.out_dir / "label2idx.json").write_text(json.dumps(label2idx, indent=2))
    print(f"{n_classes} Cosmos classes: {list(label2idx)}")

    feature_cols = _default_feature_cols()
    # Keep only columns that actually exist in df_features
    feature_cols = [c for c in feature_cols if c in df_features.columns]
    n_feats = len(feature_cols)
    print(f"{n_feats} feature columns")

    # ── Train / val / test split ──────────────────────────────────────────────
    all_pids = list(df_features.index.get_level_values("pid").unique())
    random.shuffle(all_pids)
    n_test = max(1, int(len(all_pids) * args.test_frac))
    n_val = max(1, int(len(all_pids) * args.val_frac))
    test_pids = all_pids[:n_test]
    val_pids = all_pids[n_test:n_test + n_val]
    train_pids = all_pids[n_test + n_val:]
    print(f"Split: {len(train_pids)} train / {len(val_pids)} val / {len(test_pids)} test probes")

    # Build datasets with dummy stats first to compute real stats from train set
    dummy_mean = np.zeros(n_feats, dtype=np.float32)
    dummy_std = np.ones(n_feats, dtype=np.float32)
    common = dict(df_features=df_features, feature_cols=feature_cols,
                  feat_mean=dummy_mean, feat_std=dummy_std,
                  label2idx=label2idx, ba=ba)
    train_ds = ChannelFeaturesDataset(pids=train_pids, **common)

    stats_path = args.out_dir.joinpath("channel_feat_stats.npz")
    if stats_path.exists():
        d = np.load(stats_path)
        feat_mean, feat_std = d["mean"].astype(np.float32), d["std"].astype(np.float32)
        print("Loaded feature stats from cache")
    else:
        print("Computing feature stats from train set ...")
        feat_mean, feat_std = compute_stats(train_ds)
        np.savez(stats_path, mean=feat_mean, std=feat_std, feature_cols=np.array(feature_cols))

    # Rebuild datasets with correct normalization
    common.update(feat_mean=feat_mean, feat_std=feat_std)
    train_ds = ChannelFeaturesDataset(pids=train_pids, **common)
    val_ds = ChannelFeaturesDataset(pids=val_pids, **common)
    test_ds = ChannelFeaturesDataset(pids=test_pids, **common)
    print(f"[ds] {len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test")

    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True,
                              collate_fn=collate_single, num_workers=4, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False,
                            collate_fn=collate_single, num_workers=4, pin_memory=pin)

    # ── Class weights (inverse frequency from soft mass) ──────────────────────
    mass = np.zeros(n_classes, dtype=np.float64)
    for pid in train_ds.pids:
        mass += train_ds._get_soft(pid).sum(axis=0)
    total = max(1.0, mass.sum())
    cw = total / (n_classes * np.maximum(mass, 1.0))
    cw = np.minimum(cw, 10.0)
    cw[mass == 0] = 0.0
    cw_t = torch.from_numpy(cw).float().to(device)

    # ── Model ─────────────────────────────────────────────────────────────────
    planes = [int(x) for x in args.planes.split(",")]
    nsamples = [int(x) for x in args.nsample.split(",")]
    model = ChannelPTSegmenter(
        n_classes=n_classes, n_channel_features=n_feats,
        feat_dim=args.feat_dim, planes=planes, nsamples=nsamples,
        share_planes=args.share_planes,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"ChannelPTSegmenter: {n_params:,} parameters")

    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    # ── Training loop ─────────────────────────────────────────────────────────
    log_path = args.out_dir.joinpath("train_log.csv")
    best_f1 = -np.inf
    with open(log_path, "w") as log_fh:
        log_fh.write("epoch,train_loss,tr_miou,tr_f1,val_loss,va_miou,va_f1,lr\n")
        for epoch in range(args.epochs):
            tr = run_epoch_channel(model, train_loader, optimiser, device, n_classes,
                                   class_weights=cw_t)
            va = run_epoch_channel(model, val_loader, None, device, n_classes,
                                   class_weights=cw_t)
            scheduler.step()
            lr_now = scheduler.get_last_lr()[0]
            print(
                f"[{epoch + 1:03d}/{args.epochs}]  "
                f"tr L={tr['loss']:.4f} mIoU={tr['miou']:.4f} F1={tr['macro_f1']:.4f}  |  "
                f"va L={va['loss']:.4f} mIoU={va['miou']:.4f} F1={va['macro_f1']:.4f}  "
                f"lr={lr_now:.2e}"
            )
            log_fh.write(
                f"{epoch + 1},{tr['loss']:.6f},{tr['miou']:.6f},{tr['macro_f1']:.6f},"
                f"{va['loss']:.6f},{va['miou']:.6f},{va['macro_f1']:.6f},{lr_now:.2e}\n"
            )
            log_fh.flush()
            ckpt = {"epoch": epoch, "model": model.state_dict(),
                    "optimiser": optimiser.state_dict(), "scheduler": scheduler.state_dict(),
                    "feature_cols": feature_cols, "label2idx": label2idx,
                    "feat_mean": feat_mean, "feat_std": feat_std}
            torch.save(ckpt, args.out_dir.joinpath("last_model.pth"))
            if va["macro_f1"] > best_f1:
                best_f1 = va["macro_f1"]
                torch.save(ckpt, args.out_dir.joinpath("best_model.pth"))
                print(f"  ↑ New best val F1 = {best_f1:.4f}")

    # ── Test evaluation ───────────────────────────────────────────────────────
    best_ckpt = args.out_dir.joinpath("best_model.pth")
    if best_ckpt.exists():
        model.load_state_dict(torch.load(best_ckpt, map_location=device, weights_only=False)["model"])
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             collate_fn=collate_single, num_workers=4, pin_memory=pin)
    te = run_epoch_channel(model, test_loader, None, device, n_classes, class_weights=cw_t)
    print(f"\n[TEST] L={te['loss']:.4f}  mIoU={te['miou']:.4f}  F1={te['macro_f1']:.4f}")
    args.out_dir.joinpath("test_metrics.json").write_text(json.dumps(te, indent=2))


if __name__ == "__main__":
    main()