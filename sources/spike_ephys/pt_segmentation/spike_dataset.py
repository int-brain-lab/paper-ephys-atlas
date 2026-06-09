"""
SpikeProbeDataset: one PID = one sample (subset of K individual spikes).

Reads per-spike denoised waveforms + localizations from HDF5 files saved by
dartsort_save_waveforms.py, and produces batches compatible with train.py's
collate_single / run_epoch.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from spike_ephys.pt_segmentation.dataset import (
    acronym_to_cosmos_idx,
    bregma_to_soft_labels,
)


# Filter thresholds (µm, probe frame)
X_MAX = 200.0           # |x| bound (probe half-width + margin)
Y_MAX = 500.0           # |y| bound (lateral into tissue)
Z_MIN = -100.0          # z_abs lower bound (probe tip ~ 0)
Z_MAX_DEPTH = 4500.0    # z_abs upper bound (probe length ~ 3840)


class SpikeProbeDataset(Dataset):
    """One PID per __getitem__; returns (p, wvf, acg, labels[, soft][, bregma]).

    Matches the wvf_acg branch of train.py's run_epoch: acg is returned as a
    zero tensor (unused when wvf_only=True on the model side).
    """

    def __init__(
        self,
        h5_dir: str | Path,
        pids: list[str],
        label2idx: dict[str, int],
        channels_pqt: str | Path,
        n_spikes: int = 8000,
        augment: bool = False,
        use_soft_labels: bool = False,
        return_bregma: bool = True,
        seed: int = 0,
        min_amp: float = 0.0,
        peak_channel_only: bool = False,
    ):
        self.h5_dir = Path(h5_dir)
        self.pids = list(pids)
        self.label2idx = label2idx
        self.n_spikes = n_spikes
        self.augment = augment
        self.use_soft_labels = use_soft_labels
        self.return_bregma = return_bregma
        self.ba = None  # set after init if use_soft_labels
        self._rng = np.random.default_rng(seed)
        self.min_amp = float(min_amp)
        self.peak_channel_only = peak_channel_only

        # Per-PID per-channel coordinates (bregma, mm) indexed by raw probe channel.
        # *_target = planned trajectory (model input feature)
        # x/y/z   = real histology-aligned location (used for label lookup)
        ch_df = pd.read_parquet(
            channels_pqt,
            columns=["x_target", "y_target", "z_target", "x", "y", "z"],
        )
        self._target_loc: dict[str, np.ndarray] = {}   # planned (input)
        self._real_loc: dict[str, np.ndarray] = {}     # histology (labels)
        for pid, grp in ch_df.groupby(level="pid"):
            tgt = grp[["x_target", "y_target", "z_target"]].values.astype(np.float32) * 1e3
            real = grp[["x", "y", "z"]].values.astype(np.float32) * 1e3
            self._target_loc[pid] = tgt
            self._real_loc[pid] = real

        # Per-pid caches (lazy, populated on first __getitem__ per worker).
        self._h5_handles: dict[str, h5py.File] = {}
        self._cluster_peak_bregma: dict[str, np.ndarray] = {}   # cid-sorted-idx -> (3,)
        self._cluster_hard_labels: dict[str, np.ndarray] = {}   # cid-sorted-idx -> int
        self._cluster_soft_labels: dict[str, np.ndarray] = {}   # cid-sorted-idx -> (C,)
        self._cid_to_row: dict[str, dict[int, int]] = {}        # cid -> row in per-cluster arrays

        # Drop pids missing h5 or rms info
        self.pids = [p for p in self.pids if (self.h5_dir / f"{p}.h5").exists()]
        if not self.pids:
            raise RuntimeError(f"No h5 files found under {self.h5_dir}")

    def __len__(self) -> int:
        return len(self.pids)

    # -- helpers --------------------------------------------------------------

    def _open(self, pid: str) -> h5py.File:
        if pid not in self._h5_handles:
            self._h5_handles[pid] = h5py.File(self.h5_dir / f"{pid}.h5", "r")
        return self._h5_handles[pid]

    def _prepare_cluster_arrays(self, pid: str):
        if pid in self._cid_to_row:
            return
        f = self._open(pid)
        cluster_ids_unique = f["cluster_ids_unique"][:]
        channel_maps = f["cluster_channel_maps"][:]   # (n_clusters, 40) probe channel per local ch
        self._cid_to_row[pid] = {int(c): i for i, c in enumerate(cluster_ids_unique)}

        # Peak probe channel per cluster: heuristic — first channel in the local
        # neighborhood is the cluster's peak channel (IBL extraction convention).
        # This avoids reading 1000 individual waveforms from gzipped HDF5.
        peak_probe_ch = channel_maps[:, 0].astype(np.int64)

        # Map peak probe ch -> two bregma coords:
        #   peak_bregma_target = planned trajectory (model INPUT feature)
        #   peak_bregma_real   = histology-aligned (used to derive LABELS only)
        ch_tgt = self._target_loc.get(pid)
        ch_real = self._real_loc.get(pid)
        if ch_tgt is None or ch_real is None:
            raise RuntimeError(f"No bregma coords for pid {pid} in channels.pqt")
        peak_bregma_target = np.zeros((len(cluster_ids_unique), 3), dtype=np.float32)
        peak_bregma_real = np.zeros((len(cluster_ids_unique), 3), dtype=np.float32)
        for i, pc in enumerate(peak_probe_ch):
            if 0 <= pc < ch_tgt.shape[0]:
                peak_bregma_target[i] = ch_tgt[pc]
                peak_bregma_real[i] = ch_real[pc]
            else:
                peak_bregma_target[i] = ch_tgt[0]
                peak_bregma_real[i] = ch_real[0]
        # Cache: target_loc (model feature) and real (used for labels)
        self._cluster_peak_bregma[pid] = peak_bregma_target
        peak_bregma = peak_bregma_real  # local alias used by label lookup below

        # Soft labels per cluster (shared across all spikes of that cluster)
        if self.use_soft_labels:
            if self.ba is None:
                raise RuntimeError("use_soft_labels=True requires self.ba (AllenAtlas)")
            self._cluster_soft_labels[pid] = bregma_to_soft_labels(
                peak_bregma, self.label2idx, self.ba
            )

        # Hard labels: query atlas acronym at peak bregma
        if self.ba is None:
            self._cluster_hard_labels[pid] = np.zeros(len(cluster_ids_unique), dtype=np.int64)
        else:
            from iblatlas.regions import BrainRegions
            br = BrainRegions()
            xyz_m = peak_bregma.astype(np.float64) * 1e-3
            aid = self.ba.get_labels(xyz_m, mode="clip")   # allen atlas id array
            # Convert atlas id -> acronym via ba.regions.id2acronym equivalent
            valid = aid > 0
            acronyms = np.array(["root"] * len(aid))
            if valid.any():
                ids_all = self.ba.regions.id
                acr_all = self.ba.regions.acronym
                # Map each id to its row index
                id_to_idx = {int(i): k for k, i in enumerate(ids_all)}
                for k, a in enumerate(aid):
                    if a > 0 and int(a) in id_to_idx:
                        acronyms[k] = acr_all[id_to_idx[int(a)]]
            self._cluster_hard_labels[pid] = acronym_to_cosmos_idx(
                acronyms, self.label2idx, br
            )

    # -- main entry -----------------------------------------------------------

    def __getitem__(self, idx: int):
        pid = self.pids[idx]
        self._prepare_cluster_arrays(pid)
        f = self._open(pid)

        # Load per-spike arrays
        x = f["x"][:]
        y = f["y"][:]
        z_abs = f["z_abs"][:]
        amp = f["amp"][:]
        cluster_ids = f["cluster_ids"][:]
        n_total = x.shape[0]

        # Geometry outlier filter
        valid = (
            np.isfinite(x) & np.isfinite(y) & np.isfinite(z_abs)
            & (np.abs(x) < X_MAX)
            & (np.abs(y) < Y_MAX)
            & (z_abs > Z_MIN) & (z_abs < Z_MAX_DEPTH)
        )
        # Minimum amplitude (denoised ptp in z-score units)
        if self.min_amp > 0:
            valid &= amp > self.min_amp

        valid_idx = np.where(valid)[0]
        # Fallbacks to keep DDP synchronized: if too few pass strict filter,
        # progressively relax to ensure ≥ MIN_K spikes returned.
        MIN_K = max(64, min(self.n_spikes, 64))
        if valid_idx.size < MIN_K:
            # First fallback: drop amp filter
            relaxed = (
                np.isfinite(x) & np.isfinite(y) & np.isfinite(z_abs)
                & (np.abs(x) < X_MAX) & (np.abs(y) < Y_MAX)
                & (z_abs > Z_MIN) & (z_abs < Z_MAX_DEPTH)
            )
            valid_idx = np.where(relaxed)[0]
        if valid_idx.size < MIN_K:
            # Second fallback: any finite (x, z)
            valid_idx = np.where(
                np.isfinite(x) & np.isfinite(z_abs)
            )[0]
        if valid_idx.size == 0:
            # Last resort: take the first MIN_K rows even if NaN/garbage
            valid_idx = np.arange(min(MIN_K, n_total))

        K = min(self.n_spikes, valid_idx.size)
        sel = self._rng.choice(valid_idx, K, replace=False)
        sel = np.sort(sel)  # sequential HDF5 reads

        # Load waveforms for selected spikes
        wvf = f["denoised_waveforms"][sel].astype(np.float32)   # (K, 121, 40)
        wvf = np.nan_to_num(wvf, nan=0.0)
        if self.peak_channel_only:
            # Per-spike peak channel by ptp; keep as (K, 121, 1) for encoder API
            ptp = wvf.max(axis=1) - wvf.min(axis=1)             # (K, 40)
            peak = ptp.argmax(axis=1)                            # (K,)
            wvf = wvf[np.arange(wvf.shape[0]), :, peak][:, :, None]  # (K, 121, 1)

        # PT positions: per-spike dartsort localization (probe frame, µm → mm)
        p_xyz = np.stack([x[sel], y[sel], z_abs[sel]], axis=1).astype(np.float32) * 1e-3

        # target_loc (bregma mm) from cluster peak channel — filter unknown cids
        cid = cluster_ids[sel]
        cid2row = self._cid_to_row[pid]
        n_clusters = len(self._cluster_peak_bregma[pid])
        keep_mask = np.array(
            [int(c) in cid2row and cid2row[int(c)] < n_clusters for c in cid]
        )
        if not keep_mask.all():
            sel = sel[keep_mask]
            cid = cid[keep_mask]
            wvf = wvf[keep_mask]
            p_xyz = p_xyz[keep_mask]
        rows = np.array([cid2row[int(c)] for c in cid], dtype=np.int64)
        target_bregma = self._cluster_peak_bregma[pid][rows]   # (K', 3)

        # Labels
        if self.use_soft_labels:
            labels_soft = self._cluster_soft_labels[pid][rows]     # (K, C)
            labels_hard = labels_soft.argmax(axis=1).astype(np.int64)
        else:
            labels_hard = self._cluster_hard_labels[pid][rows]

        # Light augmentation: jitter p0 in mm
        if self.augment and K > 0:
            noise = self._rng.normal(0, 0.002, size=p_xyz.shape).astype(np.float32)
            p_xyz = p_xyz + noise

        p0 = torch.from_numpy(p_xyz)
        wvf_t = torch.from_numpy(wvf)
        acg_t = torch.zeros(K, 10, 100, dtype=torch.float32)  # dummy, wvf_only=True
        labels_t = torch.from_numpy(labels_hard)

        out = [p0, wvf_t, acg_t, labels_t]
        if self.use_soft_labels:
            out.append(torch.from_numpy(labels_soft.astype(np.float32)))
        if self.return_bregma:
            out.append(torch.from_numpy(target_bregma.astype(np.float32)))
        return tuple(out)
