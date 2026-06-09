"""
Datasets for Point Transformer brain region segmentation.

Provides:
  RealProbeDataset      – one IBL probe NPZ file = one sample
  SimulatedProbeDataset – pool all neurons, simulate random linear insertions
  MixedDataset          – combines both with a mixing ratio
  build_label_mapping   – builds Cosmos-level label2idx dict
"""

import json
import random
from pathlib import Path
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import Dataset
from scipy.ndimage import gaussian_filter, map_coordinates


@lru_cache(maxsize=4)
def load_latents_lookup(npz_path: str):
    """Load precomputed stage-1 latents keyed by (pid, cluster_id).

    Returns (key_to_row, wvf_lat_all, acg_lat_all):
      key_to_row : {(pid_str, cluster_id_int): row_index}
      wvf_lat_all: (N, D_w) float32
      acg_lat_all: (N, D_a) float32
    Cached so repeat construction (real + sim + val datasets) loads once.
    """
    d = np.load(npz_path, allow_pickle=True)
    pids = d["pid"].astype(str)
    cids = d["cluster_ids"].astype(np.int64)
    wvf_lat = d["waveform_latent"].astype(np.float32)
    acg_lat = d["acg_latent"].astype(np.float32)
    key_to_row = {(p, int(c)): i for i, (p, c) in enumerate(zip(pids, cids))}
    return key_to_row, wvf_lat, acg_lat

# ─────────────────────────────────────────────────────────────────────────────
# Cosmos label mapping
# ─────────────────────────────────────────────────────────────────────────────

def build_label_mapping(npz_dir: str | Path,
                         exclude_root: bool = False) -> dict[str, int]:
    """
    Scan all NPZ files, collect unique Cosmos-level region acronyms,
    return sorted label → int mapping.
    """
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    npz_dir = Path(npz_dir)
    cosmos_set: set[str] = set()
    for f in npz_dir.glob("*_wvf_3dacg.npz"):
        data = np.load(f, allow_pickle=True)
        acronyms = data["acronym"].astype(str)
        cosmos = br.acronym2acronym(acronyms, mapping="Cosmos")
        cosmos_set.update(cosmos.tolist())
    cosmos_set.discard("void")
    cosmos_set.discard("")
    if exclude_root:
        cosmos_set.discard("root")
    label2idx = {lab: i for i, lab in enumerate(sorted(cosmos_set))}
    return label2idx


def build_label_mapping_from_pqt(pqt_path: str | Path,
                                  exclude_root: bool = False) -> dict[str, int]:
    """Build Cosmos label mapping from a clusters parquet file."""
    import pandas as pd
    from iblatlas.regions import BrainRegions
    br = BrainRegions()
    df = pd.read_parquet(pqt_path, columns=["acronym"])
    acronyms = df["acronym"].values.astype(str)
    cosmos = br.acronym2acronym(acronyms, mapping="Cosmos")
    cosmos_set = set(cosmos.tolist())
    cosmos_set.discard("void")
    cosmos_set.discard("")
    if exclude_root:
        cosmos_set.discard("root")
    return {lab: i for i, lab in enumerate(sorted(cosmos_set))}


def acronym_to_cosmos_idx(acronyms: np.ndarray,
                           label2idx: dict[str, int],
                           br=None) -> np.ndarray:
    """Map fine acronym array to integer Cosmos labels (unknown → 0)."""
    if br is None:
        from iblatlas.regions import BrainRegions
        br = BrainRegions()
    cosmos = br.acronym2acronym(acronyms.astype(str), mapping="Cosmos")
    return np.array([label2idx.get(c, 0) for c in cosmos], dtype=np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# Atlas soft labels
# ─────────────────────────────────────────────────────────────────────────────

_SOFT_VOLUME_CACHE: dict = {}   # keyed by id(ba) → (soft_vol, cosmos_indices)
_MERFISH_CACHE: dict = {}       # keyed by merfish_level → (volume, labels)


def _get_soft_volume(ba, label2idx, sigma=2, mapping="Cosmos"):
    """Build or retrieve cached Gaussian-smoothed soft probability volume.

    Returns:
        soft_vol: (W, H, D, n_classes) float32 — probability per voxel per class
    """
    cache_key = (id(ba), mapping)
    if cache_key in _SOFT_VOLUME_CACHE:
        return _SOFT_VOLUME_CACHE[cache_key]

    n_classes = len(label2idx)

    # Map annotation volume via the requested mapping
    mapped = ba.regions.mappings[mapping]   # allen_idx → mapped region idx
    volume = mapped[ba.label]               # (W, H, D) mapped region indices

    # Build mapped_idx → class_idx lookup
    unique_mapped = np.unique(volume)
    mapped_to_class = np.zeros(int(unique_mapped.max()) + 1, dtype=np.int32)
    root_class = label2idx.get("root", 0)
    for ci in unique_mapped:
        acro = ba.regions.acronym[ci]
        mapped_to_class[ci] = label2idx.get(acro, root_class)

    class_volume = mapped_to_class[volume]  # (W, H, D) → class indices 0..n_classes-1

    # Gaussian-smooth each class's binary mask
    soft_vol = np.zeros((*volume.shape, n_classes), dtype=np.float32)
    for c in range(n_classes):
        smoothed = gaussian_filter((class_volume == c).astype(np.float32), sigma=sigma)
        soft_vol[..., c] = smoothed

    # Normalize per voxel (sum to 1)
    row_sum = soft_vol.sum(axis=-1, keepdims=True)
    row_sum = np.maximum(row_sum, 1e-8)
    soft_vol /= row_sum

    _SOFT_VOLUME_CACHE[cache_key] = soft_vol
    return soft_vol


def bregma_to_soft_labels(xyz_mm, label2idx, ba, sigma=2, mapping="Cosmos"):
    """Look up soft probability labels from the Allen atlas at bregma coordinates.

    Args:
        xyz_mm: (N, 3) bregma coordinates in mm
        label2idx: dict mapping region acronym → class index
        ba: AllenAtlas instance (25 µm) — must have `mapping` registered in ba.regions.mappings
        sigma: Gaussian smoothing sigma in voxels
        mapping: parcellation mapping name (e.g. "Cosmos", "Lyra", "Draco")

    Returns:
        (N, n_classes) float32, rows sum to 1.0
    """
    n_classes = len(label2idx)
    soft_vol = _get_soft_volume(ba, label2idx, sigma=sigma, mapping=mapping)

    # Convert mm → metres for atlas API
    xyz_m = xyz_mm.astype(np.float64) * 1e-3

    # Convert bregma metres → voxel indices
    # ba.bc.xyz2i returns (ix, iy, iz) in xyz order, but ba.label is stored
    # as (AP=y, ML=x, DV=z), so we index as [iy, ix, iz]
    vox = ba.bc.xyz2i(xyz_m)  # (N, 3) — columns are (ix, iy, iz)
    ix, iy, iz = vox[:, 0], vox[:, 1], vox[:, 2]

    # Clamp to volume bounds (volume axes: 0=AP=y, 1=ML=x, 2=DV=z)
    iy = np.clip(iy, 0, soft_vol.shape[0] - 1)
    ix = np.clip(ix, 0, soft_vol.shape[1] - 1)
    iz = np.clip(iz, 0, soft_vol.shape[2] - 1)

    # Look up soft probabilities
    soft = soft_vol[iy, ix, iz]  # (N, n_classes)

    return soft.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# MERFISH cell-type soft labels
# ─────────────────────────────────────────────────────────────────────────────

def _get_merfish_volume(level: str = "class", seed: int = 42):
    """Load, preprocess, and cache MERFISH cell-type probability volume.

    Follows the implementation in classifier/predictor.py:
    - Drops last 5 non-neuronal classes (Astro-Epen, OPC-Oligo, OEC, Vascular, Immune)
    - Normalizes per-voxel across types (columns sum to 1)
    - Fills all-NaN voxels with random Dirichlet

    Returns:
        volume: (n_types, dim0, dim1, dim2) float32 — per-voxel probabilities
        n_types: int — number of neuronal cell types
    """
    if level in _MERFISH_CACHE:
        return _MERFISH_CACHE[level]

    from iblatlas.atlas import AllenAtlas
    merfish_dir = AllenAtlas._get_cache_dir() / "merfish"
    vol = np.load(merfish_dir / f"merfish_{level}.npy").astype(np.float32)
    vol = vol[:-5]  # drop non-neuronal classes
    vol = np.nan_to_num(vol, nan=0.0)
    vol = np.stack([gaussian_filter(vol[c], sigma=0.5)
                    for c in range(vol.shape[0])])
    vol = vol / (np.sum(vol, axis=0, keepdims=True) + 1e-10)
    n_types = vol.shape[0]
    _MERFISH_CACHE[level] = (vol, n_types)
    return vol, n_types


def bregma_to_merfish_labels(xyz_mm, ba, level: str = "class"):
    """Look up MERFISH cell-type distribution at bregma coordinates.

    Uses scale=8 downsampling and axis permutation matching encoding_utils.py:
    vol[:, xi/8, zi/8, yi/8].

    Args:
        xyz_mm: (N, 3) bregma coordinates in mm
        ba: AllenAtlas instance (25 µm)
        level: 'class' (29 neuronal types), 'subclass', or 'neurotransmitter'

    Returns:
        (N, n_types) float32, rows sum to ~1.0
    """
    vol, n_types = _get_merfish_volume(level)
    scale = 8

    xyz_m = xyz_mm.astype(np.float64) * 1e-3
    ijk = ba.bc.xyz2i(xyz_m)  # (N, 3) — (xi, yi, zi) at 25µm
    xi, yi, zi = ijk[:, 0], ijk[:, 1], ijk[:, 2]

    # MERFISH volume layout: (types, dim0, dim1, dim2)
    # Axis mapping from encoding_utils: vol[:, xi/scale, zi/scale, yi/scale]
    # Bilinear interpolation via map_coordinates (matching predictor.py reference)
    coords = np.array([
        np.clip(xi / scale, 0, vol.shape[1] - 1),
        np.clip(zi / scale, 0, vol.shape[2] - 1),
        np.clip(yi / scale, 0, vol.shape[3] - 1),
    ])  # (3, N)
    return np.stack([map_coordinates(vol[c], coords, order=1, mode='nearest')
                     for c in range(n_types)], axis=-1).astype(np.float32)  # (N, n_types)


def fit_merfish_pca(level: str = "class", n_components: int = 10):
    """Fit PCA on all valid voxels of the MERFISH volume.

    Returns a fitted sklearn PCA object.
    """
    from sklearn.decomposition import PCA
    vol, _ = _get_merfish_volume(level)
    flat = vol.reshape(vol.shape[0], -1).T  # (n_voxels, n_types)
    valid = ~np.isnan(flat).any(axis=1) & (flat.sum(axis=1) > 0.01)
    pca = PCA(n_components=n_components)
    pca.fit(flat[valid])
    return pca


# ─────────────────────────────────────────────────────────────────────────────
# Neuropixels 1.0 probe geometry
# ─────────────────────────────────────────────────────────────────────────────

NP1_GEOM_PATH = Path("/projects/bdeu/hyu12/data/ephys-atlas/NP1_geom.npy")

_NP1_GEOM: np.ndarray | None = None


def get_np1_geometry() -> np.ndarray:
    """Cached loader for NP1 channel geometry: (384, 2) of (x_um, y_um)."""
    global _NP1_GEOM
    if _NP1_GEOM is None:
        geom = np.load(NP1_GEOM_PATH)
        assert geom.shape == (384, 2), f"Unexpected geometry shape: {geom.shape}"
        _NP1_GEOM = geom.astype(np.float32)
    return _NP1_GEOM


def peak_channel_to_probe_xyz(peak_channels: np.ndarray,
                               jitter_sigma: float = 2.0,
                               jitter_clip: float = 5.0) -> np.ndarray:
    """Convert peak channel indices to 3D probe-relative coordinates in mm.

    Looks up (x_um, y_um) from the NP1 geometry, pads to 3D, adds Gaussian
    jitter in all 3 dimensions to break zero-distance ties, then converts
    um → mm.

    Args:
        peak_channels: (N,) int array of channel indices (0-383)
        jitter_sigma: std dev of Gaussian jitter in micrometres
        jitter_clip: max absolute jitter in micrometres

    Returns:
        (N, 3) float32 array in mm
    """
    geom = get_np1_geometry()  # (384, 2)
    xy_um = geom[peak_channels].copy()  # (N, 2)

    # Pad to 3D: (x_um, y_um, 0)
    xyz_um = np.zeros((len(peak_channels), 3), dtype=np.float32)
    xyz_um[:, :2] = xy_um

    # Add 3D jitter to break ties between neurons on the same channel
    jitter = np.clip(
        jitter_sigma * np.random.randn(*xyz_um.shape),
        -jitter_clip, jitter_clip,
    ).astype(np.float32)
    xyz_um += jitter

    # Convert um → mm
    return xyz_um / 1000.0


# ─────────────────────────────────────────────────────────────────────────────
# Augmentation helpers (adapted from POSTECH transform.py)
# ─────────────────────────────────────────────────────────────────────────────

def has_valid_waveforms(npz_path: Path) -> bool:
    """Return True if the probe NPZ has at least some non-NaN waveforms."""
    try:
        d = np.load(npz_path, allow_pickle=True)
        wvf = d["mean_waveforms"]
        if wvf.dtype == object:
            return False
        return not np.isnan(wvf.astype(np.float32)).all()
    except Exception:
        return False


def select_best_channel(wvf: np.ndarray) -> np.ndarray:
    """Select the channel with largest peak-to-peak amplitude per neuron.

    Input:  (N, T, n_ch)   – all-channel mean waveforms
    Output: (N, T)          – single-channel waveform per neuron
    """
    best_ch = np.argmax(np.ptp(wvf, axis=1), axis=1)   # (N,)
    return wvf[np.arange(len(wvf)), :, best_ch]         # (N, T)


def normalize_waveforms(wvf: np.ndarray) -> np.ndarray:
    """Per-neuron amplitude normalization so max |wvf| <= 1.

    Input/Output: (N, T) single-channel waveforms.
    """
    max_abs = np.abs(wvf).max(axis=1, keepdims=True)  # (N, 1)
    max_abs = np.maximum(max_abs, 1e-8)
    return (wvf / max_abs).astype(np.float32)


def peak_align_waveforms(wvf: np.ndarray, target_idx: int = 40) -> np.ndarray:
    """Align waveforms so the peak (max absolute value) is at target_idx.

    Handles both negative (trough) and positive spikes by aligning on
    the sample with the largest absolute amplitude.

    Input/Output: (N, T) single-channel waveforms.
    """
    N, T = wvf.shape
    aligned = np.zeros_like(wvf)
    for i in range(N):
        peak = int(np.argmax(np.abs(wvf[i])))
        shift = target_idx - peak
        aligned[i] = np.roll(wvf[i], shift)
        # Zero out wrapped-around edges
        if shift > 0:
            aligned[i, :shift] = 0.0
        elif shift < 0:
            aligned[i, shift:] = 0.0
    return aligned


def normalize_waveforms_multichan(wvf: np.ndarray) -> np.ndarray:
    """Per-neuron max-abs normalization over (T, C).
    Input/Output: (N, T, C) multichannel waveforms."""
    max_abs = np.abs(wvf).max(axis=(1, 2), keepdims=True)
    max_abs = np.maximum(max_abs, 1e-8)
    return (wvf / max_abs).astype(np.float32)


def peak_align_waveforms_multichan(wvf: np.ndarray, target_idx: int = 40) -> np.ndarray:
    """Align multichannel waveforms so the best-channel peak sits at target_idx.
    All channels shift by the same amount — preserves cross-channel phase.
    Input/Output: (N, T, C) multichannel waveforms."""
    N, T, C = wvf.shape
    best_ch = np.argmax(np.ptp(wvf, axis=1), axis=1)        # (N,)
    aligned = np.zeros_like(wvf)
    for i in range(N):
        peak = int(np.argmax(np.abs(wvf[i, :, best_ch[i]])))
        shift = target_idx - peak
        aligned[i] = np.roll(wvf[i], shift, axis=0)
        if shift > 0:
            aligned[i, :shift] = 0.0
        elif shift < 0:
            aligned[i, shift:] = 0.0
    return aligned


# ─────────────────────────────────────────────────────────────────────────────
# NEMO-style modality augmentations, vectorized over (N, ...) neuron batches.
# Ports nemo/data/augmentation.py with batched numpy ops (avoids per-neuron
# RandomApply overhead). Each function applies independently per-neuron with
# probability `p`; a Bernoulli(p) mask decides which neurons get the aug.
# ─────────────────────────────────────────────────────────────────────────────

def _per_neuron_mask(N: int, p: float) -> np.ndarray:
    return np.random.random(N) < p


def aug_wvf_amp_jitter(wvf: np.ndarray, p: float, lo: float = 0.9, hi: float = 1.1) -> np.ndarray:
    """(N, T) or (N, T, C): per-neuron amplitude scaling. Mirrors NEMO AmpJitter."""
    if p <= 0:
        return wvf
    N = wvf.shape[0]
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return wvf
    out = wvf.astype(np.float32, copy=True)
    scales = np.random.uniform(lo, hi, size=sel.sum()).astype(np.float32)
    if wvf.ndim == 2:
        out[sel] = out[sel] * scales[:, None]
    else:
        out[sel] = out[sel] * scales[:, None, None]
    return out


def aug_wvf_gaussian_noise(wvf: np.ndarray, p: float, std: float = 0.1) -> np.ndarray:
    """(N, T) or (N, T, C): noise scaled by each neuron's own std. Mirrors NEMO WvfGaussianNoise."""
    if p <= 0 or std <= 0:
        return wvf
    N = wvf.shape[0]
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return wvf
    out = wvf.astype(np.float32, copy=True)
    flat = out[sel].reshape(sel.sum(), -1)
    per_neuron_std = flat.std(axis=1).astype(np.float32)
    noise = np.random.normal(0, 1, size=out[sel].shape).astype(np.float32)
    if wvf.ndim == 2:
        out[sel] = out[sel] + noise * (per_neuron_std[:, None] * std)
    else:
        out[sel] = out[sel] + noise * (per_neuron_std[:, None, None] * std)
    return out


def aug_acg_temporal_smooth(acg: np.ndarray, p: float, sigma: float = 2.0) -> np.ndarray:
    """(N, F, T): per-neuron temporal Gaussian smoothing. Mirrors NEMO TemporalGaussianSmoothing."""
    if p <= 0 or sigma <= 0:
        return acg
    N = acg.shape[0]
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return acg
    out = acg.astype(np.float32, copy=True)
    # gaussian_filter doesn't support per-element axes; smooth only along the
    # last (time) axis with sigma=(0, sigma) for each (F, T) slice.
    for i in np.where(sel)[0]:
        out[i] = gaussian_filter(out[i], sigma=(0, sigma))
    return out


def aug_acg_temporal_jitter(acg: np.ndarray, p: float, max_jitter: int = 3) -> np.ndarray:
    """(N, F, T): per-neuron, per-row circular time-shift in [-max, +max]. Mirrors NEMO TemporalJittering."""
    if p <= 0 or max_jitter <= 0:
        return acg
    N, F, T = acg.shape
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return acg
    out = acg.astype(np.float32, copy=True)
    sel_idx = np.where(sel)[0]
    jitters = np.random.randint(-max_jitter, max_jitter + 1, size=(len(sel_idx), F))
    base_cols = np.arange(T)
    for i, neuron_i in enumerate(sel_idx):
        col_idx = (base_cols[None, :] - jitters[i, :, None]) % T   # (F, T)
        out[neuron_i] = out[neuron_i][np.arange(F)[:, None], col_idx]
    return out


def aug_acg_amp_scale(acg: np.ndarray, p: float, lo: float = 0.9, hi: float = 1.1) -> np.ndarray:
    """(N, F, T): per-neuron multiplicative scale. Mirrors NEMO AcgAmplitudeScaling."""
    if p <= 0:
        return acg
    N = acg.shape[0]
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return acg
    out = acg.astype(np.float32, copy=True)
    scales = np.random.uniform(lo, hi, size=sel.sum()).astype(np.float32)
    out[sel] = out[sel] * scales[:, None, None]
    return out


def aug_acg_gaussian_noise(acg: np.ndarray, p: float, std: float = 0.1) -> np.ndarray:
    """(N, F, T): noise scaled by per-neuron max, clipped at 0. Mirrors NEMO AcgGaussianNoise."""
    if p <= 0 or std <= 0:
        return acg
    N = acg.shape[0]
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return acg
    out = acg.astype(np.float32, copy=True)
    per_neuron_max = out[sel].reshape(sel.sum(), -1).max(axis=1).astype(np.float32)
    noise = np.random.normal(0, 1, size=out[sel].shape).astype(np.float32)
    out[sel] = np.clip(out[sel] + noise * (per_neuron_max[:, None, None] * std), 0, np.inf)
    return out


def aug_acg_pepper_noise(acg: np.ndarray, p: float, pepper_prob: float = 0.05) -> np.ndarray:
    """(N, F, T): zero out random bins per selected neuron. Mirrors NEMO AcgPepperNoise."""
    if p <= 0 or pepper_prob <= 0:
        return acg
    N = acg.shape[0]
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return acg
    out = acg.astype(np.float32, copy=True)
    pepper = np.random.random(out[sel].shape) < pepper_prob
    out[sel][pepper] = 0.0
    return out


def aug_stpc_amp_scale(stpc: np.ndarray, p: float, lo: float = 0.9, hi: float = 1.1) -> np.ndarray:
    """(N, D): per-neuron multiplicative scale (NEMO-style, extended to stPC)."""
    if p <= 0:
        return stpc
    N = stpc.shape[0]
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return stpc
    out = stpc.astype(np.float32, copy=True)
    out[sel] = out[sel] * np.random.uniform(lo, hi, size=sel.sum()).astype(np.float32)[:, None]
    return out


def aug_stpc_gaussian_noise(stpc: np.ndarray, p: float, std: float = 0.05) -> np.ndarray:
    """(N, D): noise scaled by per-neuron std (NEMO-style, extended to stPC)."""
    if p <= 0 or std <= 0:
        return stpc
    N = stpc.shape[0]
    sel = _per_neuron_mask(N, p)
    if not sel.any():
        return stpc
    out = stpc.astype(np.float32, copy=True)
    per_neuron_std = out[sel].std(axis=1).astype(np.float32)
    noise = np.random.normal(0, 1, size=out[sel].shape).astype(np.float32)
    out[sel] = out[sel] + noise * (per_neuron_std[:, None] * std)
    return out


# Default probabilities matching NEMO's get_wvf_transform / get_acg_transform.
NEMO_AUG_DEFAULTS = {
    "wvf_amp_jitter_p":   0.4,   "wvf_amp_jitter_lo": 0.9,  "wvf_amp_jitter_hi": 1.1,
    "wvf_noise_p":        0.3,   "wvf_noise_std":     0.1,
    "acg_smooth_p":       0.5,   "acg_smooth_sigma":  2.0,
    "acg_jitter_p":       0.5,   "acg_jitter_max":    3,
    "acg_amp_p":          0.5,   "acg_amp_lo": 0.9,         "acg_amp_hi": 1.1,
    "acg_noise_p":        0.5,   "acg_noise_std":     0.1,
    "acg_pepper_p":       0.5,   "acg_pepper_prob":   0.05,
    # Light stPC augs (NEMO didn't include stPC, so conservative defaults).
    "stpc_amp_p":         0.3,   "stpc_amp_lo": 0.95,        "stpc_amp_hi": 1.05,
    "stpc_noise_p":       0.3,   "stpc_noise_std":    0.05,
}


def apply_nemo_augs(wvf: np.ndarray, acg: np.ndarray, stpc: np.ndarray | None,
                    cfg: dict) -> tuple:
    """Apply the NEMO-style augmentation bundle to (wvf, acg, [stpc]).
    cfg is NEMO_AUG_DEFAULTS or a dict with the same keys (sweep can override individual probs)."""
    wvf = aug_wvf_amp_jitter(wvf, cfg["wvf_amp_jitter_p"], cfg["wvf_amp_jitter_lo"], cfg["wvf_amp_jitter_hi"])
    wvf = aug_wvf_gaussian_noise(wvf, cfg["wvf_noise_p"], cfg["wvf_noise_std"])
    acg = aug_acg_temporal_smooth(acg, cfg["acg_smooth_p"], cfg["acg_smooth_sigma"])
    acg = aug_acg_temporal_jitter(acg, cfg["acg_jitter_p"], cfg["acg_jitter_max"])
    acg = aug_acg_amp_scale(acg, cfg["acg_amp_p"], cfg["acg_amp_lo"], cfg["acg_amp_hi"])
    acg = aug_acg_gaussian_noise(acg, cfg["acg_noise_p"], cfg["acg_noise_std"])
    acg = aug_acg_pepper_noise(acg, cfg["acg_pepper_p"], cfg["acg_pepper_prob"])
    if stpc is not None:
        stpc = aug_stpc_amp_scale(stpc, cfg["stpc_amp_p"], cfg["stpc_amp_lo"], cfg["stpc_amp_hi"])
        stpc = aug_stpc_gaussian_noise(stpc, cfg["stpc_noise_p"], cfg["stpc_noise_std"])
    return wvf, acg, stpc


def augment_multichan_wvf(wvf: np.ndarray,
                          shift_max: int = 2,
                          dropout_p: float = 0.075,
                          noise_sigma: float = 0.02) -> np.ndarray:
    """Per-neuron spatial-channel augmentation for (N, T, C) waveforms.
    - Random integer shift along C axis with zero-pad (peak-ch mis-assignment)
    - Random channel dropout (zero out ~dropout_p fraction of channels per spike)
    - Per-channel Gaussian noise (on normalized scale)
    """
    N, T, C = wvf.shape
    out = wvf.astype(np.float32, copy=True)
    for i in range(N):
        if shift_max > 0:
            s = int(np.random.randint(-shift_max, shift_max + 1))
            if s != 0:
                rolled = np.roll(out[i], s, axis=1)
                if s > 0:
                    rolled[:, :s] = 0.0
                else:
                    rolled[:, s:] = 0.0
                out[i] = rolled
        if dropout_p > 0:
            drop = np.random.rand(C) < dropout_p
            if drop.any():
                out[i][:, drop] = 0.0
    if noise_sigma > 0:
        out += (np.random.randn(*out.shape).astype(np.float32) * noise_sigma)
    return out


def half_acg(acg: np.ndarray) -> np.ndarray:
    """Drop the first half of ACG time bins, keeping bins 101: onward.

    Input:  (N, 10, 201)  →  Output: (N, 10, 100)
    """
    return acg[:, :, 101:]


def augment_xyz(xyz: np.ndarray,
                jitter_sigma: float = 0.01, jitter_clip: float = 0.05,
                flip_p: float = 0.5,
                scale_lo: float = 0.9, scale_hi: float = 1.1) -> np.ndarray:
    # Random jitter
    jitter = np.clip(jitter_sigma * np.random.randn(*xyz.shape), -jitter_clip, jitter_clip).astype(np.float32)
    xyz = xyz + jitter
    # Random ML-axis flip
    if np.random.rand() < flip_p:
        xyz = xyz.copy()
        xyz[:, 0] = -xyz[:, 0]
    # Random scale
    scale = np.float32(np.random.uniform(scale_lo, scale_hi))
    xyz = xyz * scale
    return xyz.astype(np.float32)


def augment_probe_xyz(xyz: np.ndarray,
                      jitter_sigma: float = 0.002,
                      jitter_clip: float = 0.005,
                      flip_p: float = 0.5,
                      scale_lo: float = 0.95,
                      scale_hi: float = 1.05) -> np.ndarray:
    """Augment probe-relative coordinates (in mm).

    Smaller jitter and scale than augment_xyz because the probe coordinate
    space is much narrower (~0.048 × 3.82 mm).
    """
    jitter = np.clip(
        jitter_sigma * np.random.randn(*xyz.shape),
        -jitter_clip, jitter_clip,
    ).astype(np.float32)
    xyz = xyz + jitter
    # Mirror lateral axis (x) around its center
    if np.random.rand() < flip_p:
        xyz = xyz.copy()
        x_mid = (xyz[:, 0].max() + xyz[:, 0].min()) / 2.0
        xyz[:, 0] = 2 * x_mid - xyz[:, 0]
    # Gentle random scale
    scale = np.float32(np.random.uniform(scale_lo, scale_hi))
    xyz = xyz * scale
    return xyz.astype(np.float32)


def random_neuron_dropout(*arrays, drop_lo: float = 0.10,
                           drop_hi: float = 0.20) -> tuple:
    """Randomly drop 10-20% of neurons.  Accepts any number of arrays."""
    N = arrays[0].shape[0]
    keep_frac = 1.0 - np.random.uniform(drop_lo, drop_hi)
    M = max(20, int(N * keep_frac))
    if M >= N:
        return arrays
    idx = np.random.choice(N, M, replace=False)
    return tuple(a[idx] for a in arrays)


# ─────────────────────────────────────────────────────────────────────────────
# Per-channel voltage feature lookup (raw_ephys_features_denoised.pqt)
# ─────────────────────────────────────────────────────────────────────────────

def load_channel_features(features_pqt: str | Path | None,
                          feature_cols: list | None,
                          mean: np.ndarray | None,
                          std: np.ndarray | None) -> dict | None:
    """Read raw_ephys_features_denoised.pqt and return
    {pid: (n_channels, F) standardized array} with NaNs filled to 0.

    `mean`/`std` are required and must match `feature_cols` element-wise — they
    are train-set statistics computed once in train.py and reused for val/test.
    """
    if features_pqt is None or feature_cols is None:
        return None
    if mean is None or std is None:
        raise ValueError("feature_mean and feature_std required when features_pqt is set")
    import pandas as pd
    df = pd.read_parquet(features_pqt, columns=list(feature_cols))
    if df.index.names[0] != "pid":
        raise ValueError(f"raw_ephys_features pqt must be (pid, channel)-indexed; got {df.index.names}")
    out: dict[str, np.ndarray] = {}
    std_safe = np.where(std == 0, 1.0, std).astype(np.float32)
    mean = mean.astype(np.float32)
    for pid, grp in df.groupby(level="pid"):
        x = grp.loc[:, feature_cols].values.astype(np.float32)
        x = (x - mean) / std_safe
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        out[pid] = x   # (n_channels, F)
    return out


def compute_channel_feature_stats(features_pqt: str | Path,
                                   feature_cols: list,
                                   pids: list) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-feature mean/std on rows whose pid is in `pids`.
    NaNs are ignored (nanmean/nanstd)."""
    import pandas as pd
    df = pd.read_parquet(features_pqt, columns=list(feature_cols))
    pid_set = set(pids)
    mask = df.index.get_level_values("pid").isin(pid_set)
    arr = df.loc[mask, feature_cols].values.astype(np.float32)
    mean = np.nanmean(arr, axis=0).astype(np.float32)
    std  = np.nanstd(arr,  axis=0).astype(np.float32)
    std  = np.where(std == 0, 1.0, std)
    return mean, std


# ─────────────────────────────────────────────────────────────────────────────
# Real-probe dataset
# ─────────────────────────────────────────────────────────────────────────────

class RealProbeDataset(Dataset):
    """
    One IBL probe NPZ file = one sample.
    Returns (p, wvf, acg, labels[, soft_labels][, bregma]) as tensors.
    p is probe-relative coordinates in mm (from NP1 channel geometry + jitter).
    When use_soft_labels=True, also returns atlas soft probability vector per neuron.
    When return_bregma=True, also returns bregma xyz for visualization.
    """
    def __init__(self, npz_dir: str | Path, label2idx: dict[str, int],
                 augment: bool = True, return_bregma: bool = False,
                 use_soft_labels: bool = False, merfish_level: str | None = None,
                 channels_pqt: str | Path | None = None,
                 multichan_wvf: bool = False,
                 wvf_aug_shift: int = 2,
                 wvf_aug_dropout: float = 0.075,
                 wvf_aug_noise: float = 0.02,
                 features_pqt: str | Path | None = None,
                 feature_cols: list | None = None,
                 feature_mean: np.ndarray | None = None,
                 feature_std: np.ndarray | None = None,
                 drop_root: bool = False,
                 latent_npz: str | Path | None = None):
        all_files = sorted(Path(npz_dir).glob("*_wvf_3dacg.npz"))
        self.npz_files = [f for f in all_files if has_valid_waveforms(f)]
        # Precomputed stage-1 latents (wvf_latent, acg_latent) keyed by (pid, cluster_id).
        # When set, __getitem__ replaces raw wvf/acg with the corresponding latent rows
        # and skips select_best_channel / normalize / peak_align / half_acg.
        self.lat_map = None
        self.wvf_lat_all = None
        self.acg_lat_all = None
        if latent_npz is not None:
            self.lat_map, self.wvf_lat_all, self.acg_lat_all = load_latents_lookup(str(latent_npz))
            lat_pids = {k[0] for k in self.lat_map.keys()}
            kept = [f for f in self.npz_files
                    if f.stem.replace("_wvf_3dacg", "") in lat_pids]
            dropped = len(self.npz_files) - len(kept)
            self.npz_files = kept
            print(f"[RealProbeDataset] latent_npz={Path(latent_npz).name} "
                  f"({len(self.lat_map):,} rows, {len(lat_pids)} pids); "
                  f"dropped {dropped} probes without latents")
        print(f"[RealProbeDataset] {len(self.npz_files)}/{len(all_files)} probes have valid waveforms")
        self.label2idx = label2idx
        self.augment = augment
        self.return_bregma = return_bregma
        self.use_soft_labels = use_soft_labels
        self.merfish_level = merfish_level
        self.merfish_pca = None
        self.multichan_wvf = multichan_wvf
        self.wvf_aug_shift = wvf_aug_shift
        self.wvf_aug_dropout = wvf_aug_dropout
        self.wvf_aug_noise = wvf_aug_noise
        self.drop_root = drop_root
        from iblatlas.regions import BrainRegions
        self.br = BrainRegions()
        self.ba = None
        if use_soft_labels or merfish_level:
            from iblatlas.atlas import AllenAtlas
            self.ba = AllenAtlas(25)
        # Per-channel target locations from channels.pqt
        self.target_loc = None
        if channels_pqt is not None:
            import pandas as pd
            ch_df = pd.read_parquet(channels_pqt, columns=["x_target", "y_target", "z_target"])
            self.target_loc = {}
            for pid, grp in ch_df.groupby(level="pid"):
                coords = grp[["x_target", "y_target", "z_target"]].values.astype(np.float32) * 1e3  # m → mm
                self.target_loc[pid] = coords  # (n_channels, 3) in mm
        # Per-channel voltage features from raw_ephys_features_denoised.pqt
        self.channel_features = load_channel_features(
            features_pqt, feature_cols, feature_mean, feature_std)
        self.n_channel_features = (
            len(feature_cols) if self.channel_features is not None else 0
        )

    def __len__(self) -> int:
        return len(self.npz_files)

    def __getitem__(self, idx: int):
        data = np.load(self.npz_files[idx], allow_pickle=True)
        bregma_xyz = data["xyz"].astype(np.float32) * 1e3   # metres → mm
        peak_ch    = data["peak_channel"].astype(np.int32)   # (N,) channel indices
        acro       = data["acronym"]
        N = len(bregma_xyz)
        WVF_ALLCH = (128, 40)

        if self.lat_map is not None:
            # ── Replace raw wvf/acg with precomputed latents keyed by (pid, cluster_id)
            pid_str = str(data["pid"])
            cids = data["cluster_ids"].astype(np.int64)
            rows = np.array([self.lat_map.get((pid_str, int(c)), -1) for c in cids],
                            dtype=np.int64)
            ok = rows >= 0
            if not ok.all():
                bregma_xyz = bregma_xyz[ok]; peak_ch = peak_ch[ok]
                acro = acro[ok]; rows = rows[ok]
            wvf = self.wvf_lat_all[rows]     # (N, D_w)
            acg = self.acg_lat_all[rows]     # (N, D_a)
        else:
            # ── Waveforms: load (N, 128, 40), select max-PTP channel → (N, 128)
            wvf_raw = data["mean_waveforms"]
            if wvf_raw.dtype == object:
                wvf = np.zeros((N, *WVF_ALLCH), dtype=np.float32)
                for i, w in enumerate(wvf_raw):
                    w = np.nan_to_num(np.asarray(w, dtype=np.float32), nan=0.0)
                    if w.shape == WVF_ALLCH:
                        wvf[i] = w
            else:
                wvf = np.nan_to_num(wvf_raw.astype(np.float32), nan=0.0)
                if wvf.shape[1:] != WVF_ALLCH:
                    wvf = np.zeros((N, *WVF_ALLCH), dtype=np.float32)

            if self.multichan_wvf:
                wvf = normalize_waveforms_multichan(wvf)    # (N, 128, 40) normalised
                wvf = peak_align_waveforms_multichan(wvf)   # (N, 128, 40) peak-aligned
                if self.augment:
                    wvf = augment_multichan_wvf(
                        wvf, shift_max=self.wvf_aug_shift,
                        dropout_p=self.wvf_aug_dropout,
                        noise_sigma=self.wvf_aug_noise)
            else:
                wvf = select_best_channel(wvf)    # (N, 128)
                wvf = normalize_waveforms(wvf)    # (N, 128) normalised
                wvf = peak_align_waveforms(wvf)   # (N, 128) peak-aligned

            # ── ACG: handle object arrays ──────────────────────────────────────
            acg_raw = data["acg_3d"]
            if acg_raw.dtype == object:
                acg_list = [np.asarray(a, dtype=np.float32) for a in acg_raw]
                shapes = [a.shape for a in acg_list]
                if len(set(shapes)) == 1:
                    acg = np.stack(acg_list)
                else:
                    # Pad to most common shape
                    ref = (10, 201)
                    acg = np.zeros((N, *ref), dtype=np.float32)
                    for i, a in enumerate(acg_list):
                        h, w = min(a.shape[0], ref[0]), min(a.shape[1], ref[1])
                        acg[i, :h, :w] = a[:h, :w]
            else:
                acg = acg_raw.astype(np.float32)

            acg = half_acg(acg)               # (N, 10, 100) drop first half

        # Cosmos labels
        labels = acronym_to_cosmos_idx(acro, self.label2idx, self.br)

        # Truncate to minimum length in case of NPZ inconsistencies
        N_actual = min(len(bregma_xyz), len(peak_ch), len(wvf), len(acg), len(labels))
        bregma_xyz = bregma_xyz[:N_actual]
        peak_ch, wvf, acg, labels = peak_ch[:N_actual], wvf[:N_actual], acg[:N_actual], labels[:N_actual]

        # Drop neurons whose Cosmos region is "root" (when label2idx excludes it).
        if self.drop_root:
            cosmos = self.br.acronym2acronym(np.asarray(acro[:N_actual]).astype(str), mapping="Cosmos")
            keep = cosmos != "root"
            if not keep.all():
                bregma_xyz = bregma_xyz[keep]
                peak_ch    = peak_ch[keep]
                wvf        = wvf[keep]
                acg        = acg[keep]
                labels     = labels[keep]

        # Pad tiny probes by repeating rows so the U-Net always gets >= 20 neurons
        MIN_N = 20
        if len(peak_ch) < MIN_N and len(peak_ch) > 0:
            rep = int(np.ceil(MIN_N / len(peak_ch)))
            bregma_xyz = np.tile(bregma_xyz, (rep, 1))[:MIN_N]
            peak_ch = np.tile(peak_ch, rep)[:MIN_N]
            tile_shape = (rep,) + (1,) * (wvf.ndim - 1)
            wvf = np.tile(wvf, tile_shape)[:MIN_N]
            acg_tile = (rep,) + (1,) * (acg.ndim - 1)
            acg     = np.tile(acg,     acg_tile)[:MIN_N]
            labels  = np.tile(labels,  rep)[:MIN_N]

        # Compute soft labels before dropout (uses bregma coordinates)
        soft_labels = None
        if self.use_soft_labels:
            soft_labels = bregma_to_soft_labels(bregma_xyz, self.label2idx, self.ba)

        merfish_labels = None
        if self.merfish_level:
            merfish_labels = bregma_to_merfish_labels(bregma_xyz, self.ba, self.merfish_level)
            if self.merfish_pca is not None:
                merfish_labels = self.merfish_pca.transform(merfish_labels).astype(np.float32)

        if self.augment:
            dropout_arrays = [peak_ch, bregma_xyz, wvf, acg, labels]
            if soft_labels is not None:
                dropout_arrays.append(soft_labels)
            if merfish_labels is not None:
                dropout_arrays.append(merfish_labels)
            result = random_neuron_dropout(*dropout_arrays)
            i = 0
            peak_ch, bregma_xyz, wvf, acg, labels = result[0], result[1], result[2], result[3], result[4]
            i = 5
            if soft_labels is not None:
                soft_labels = result[i]; i += 1
            if merfish_labels is not None:
                merfish_labels = result[i]; i += 1

        # Convert peak channels → probe-relative 3D coords (with jitter)
        probe_xyz = peak_channel_to_probe_xyz(peak_ch)

        if self.augment:
            probe_xyz = augment_probe_xyz(probe_xyz)

        out = (
            torch.from_numpy(probe_xyz),
            torch.from_numpy(wvf),
            torch.from_numpy(acg),
            torch.from_numpy(labels),
        )
        if soft_labels is not None:
            out = out + (torch.from_numpy(soft_labels),)
        if merfish_labels is not None:
            out = out + (torch.from_numpy(merfish_labels),)
        if self.return_bregma:
            # Use per-channel target locations if available, else fall back to actual xyz
            if self.target_loc is not None:
                pid = str(data["pid"])
                if pid in self.target_loc:
                    ch_targets = self.target_loc[pid]  # (n_channels, 3) mm
                    # Clamp peak_ch to valid range
                    safe_ch = np.clip(peak_ch, 0, len(ch_targets) - 1)
                    target_xyz = ch_targets[safe_ch]  # (N, 3) mm
                else:
                    target_xyz = bregma_xyz  # fallback
            else:
                target_xyz = bregma_xyz
            out = out + (torch.from_numpy(target_xyz),)
        if self.channel_features is not None:
            pid = str(data["pid"])
            if pid in self.channel_features:
                ch_arr = self.channel_features[pid]   # (n_channels, F)
                safe_ch = np.clip(peak_ch, 0, len(ch_arr) - 1)
                feat = ch_arr[safe_ch]                # (N, F)
            else:
                feat = np.zeros((len(peak_ch), self.n_channel_features), dtype=np.float32)
            out = out + (torch.from_numpy(feat),)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Simulated-probe dataset
# ─────────────────────────────────────────────────────────────────────────────

class SimulatedProbeDataset(Dataset):
    """
    Pools all neurons from all NPZ files into a global array, then at each
    __getitem__ simulates a random linear probe insertion by selecting neurons
    within a cylinder of radius `r_mm` around a random line.
    """
    def __init__(self, npz_dir: str | Path, label2idx: dict[str, int],
                 r_mm: float = 0.5, min_neurons: int = 20,
                 n_samples: int = 2000, augment: bool = True,
                 files: list | None = None, use_soft_labels: bool = False,
                 return_bregma: bool = False, merfish_level: str | None = None,
                 channels_pqt: str | Path | None = None,
                 merfish_pca=None, multichan_wvf: bool = False,
                 wvf_aug_shift: int = 2,
                 wvf_aug_dropout: float = 0.075,
                 wvf_aug_noise: float = 0.02,
                 drop_root: bool = False):
        self.r_mm = r_mm
        self.min_neurons = min_neurons
        self.n_samples = n_samples
        self.augment = augment
        self.label2idx = label2idx
        self.use_soft_labels = use_soft_labels
        self.return_bregma = return_bregma
        self.merfish_level = merfish_level
        self.multichan_wvf = multichan_wvf
        self.wvf_aug_shift = wvf_aug_shift
        self.wvf_aug_dropout = wvf_aug_dropout
        self.wvf_aug_noise = wvf_aug_noise
        self.drop_root = drop_root
        from iblatlas.regions import BrainRegions
        self.br = BrainRegions()

        # Per-channel target locations from channels.pqt
        self._target_loc_lookup = None
        if channels_pqt is not None:
            import pandas as pd
            ch_df = pd.read_parquet(channels_pqt, columns=["x_target", "y_target", "z_target"])
            self._target_loc_lookup = {}
            for pid, grp in ch_df.groupby(level="pid"):
                coords = grp[["x_target", "y_target", "z_target"]].values.astype(np.float32) * 1e3
                self._target_loc_lookup[pid] = coords  # (n_channels, 3) mm

        # Cache NP1 channel geometry for virtual probe simulation
        self.geom = get_np1_geometry()  # (384, 2) in µm: (x_um, y_um)

        # Pool all neurons — skip probes with all-NaN waveforms
        from collections import defaultdict
        region_density_acc = defaultdict(list)  # class_idx -> [neurons_per_mm, ...]
        n_classes = len(label2idx)
        all_xyz, all_wvf, all_acg, all_labels, all_target_loc = [], [], [], [], []
        WVF_ALLCH = (128, 40)
        npz_files = files if files is not None else sorted(Path(npz_dir).glob("*_wvf_3dacg.npz"))
        for f in npz_files:
            if not has_valid_waveforms(f):
                continue
            d = np.load(f, allow_pickle=True)
            xyz  = d["xyz"].astype(np.float32) * 1e3
            acro = d["acronym"]
            Nf   = len(xyz)

            # Waveforms: load all channels, select max-PTP, normalize
            wvf_raw = d["mean_waveforms"]
            if wvf_raw.dtype == object:
                wvf = np.zeros((Nf, *WVF_ALLCH), dtype=np.float32)
                for i, w in enumerate(wvf_raw):
                    w = np.nan_to_num(np.asarray(w, np.float32), nan=0.0)
                    if w.shape == WVF_ALLCH:
                        wvf[i] = w
            else:
                wvf = np.nan_to_num(wvf_raw.astype(np.float32), nan=0.0)
                if wvf.shape[1:] != WVF_ALLCH:
                    wvf = np.zeros((Nf, *WVF_ALLCH), dtype=np.float32)

            if self.multichan_wvf:
                wvf = normalize_waveforms_multichan(wvf)    # (Nf, 128, 40) normalised
                wvf = peak_align_waveforms_multichan(wvf)   # (Nf, 128, 40) peak-aligned
            else:
                wvf = select_best_channel(wvf)    # (Nf, 128)
                wvf = normalize_waveforms(wvf)    # (Nf, 128) normalised
                wvf = peak_align_waveforms(wvf)   # (Nf, 128) peak-aligned

            # ACG
            acg_raw = d["acg_3d"]
            if acg_raw.dtype == object:
                acg_list = [np.asarray(a, np.float32) for a in acg_raw]
                try:
                    acg = np.stack(acg_list)
                except ValueError:
                    ref = (10, 201)
                    acg = np.zeros((Nf, *ref), dtype=np.float32)
                    for i, a in enumerate(acg_list):
                        h, w = min(a.shape[0], ref[0]), min(a.shape[1], ref[1])
                        acg[i, :h, :w] = a[:h, :w]
            else:
                acg = acg_raw.astype(np.float32)

            acg = half_acg(acg)               # (Nf, 10, 100) drop first half

            labs = acronym_to_cosmos_idx(acro, label2idx, self.br)
            peak_ch = d["peak_channel"].astype(np.int32)

            # Drop neurons whose Cosmos region is "root" (when excluded from label2idx).
            if self.drop_root:
                cosmos = self.br.acronym2acronym(np.asarray(acro).astype(str), mapping="Cosmos")
                keep = cosmos != "root"
                if not keep.all():
                    K = min(len(keep), len(xyz), len(wvf), len(acg), len(labs), len(peak_ch))
                    keep_k = keep[:K]
                    xyz = xyz[:K][keep_k]
                    wvf = wvf[:K][keep_k]
                    acg = acg[:K][keep_k]
                    labs = labs[:K][keep_k]
                    peak_ch = peak_ch[:K][keep_k]

            # Per-region neuron density (neurons per mm of DV extent)
            dv = xyz[:len(labs), 2]  # DV axis in bregma mm
            for c in range(n_classes):
                rmask = labs == c
                if rmask.sum() < 2:
                    continue
                extent = dv[rmask].max() - dv[rmask].min()
                if extent > 0.05:
                    region_density_acc[c].append(float(rmask.sum()) / extent)

            # Per-neuron target location from channels.pqt
            if self._target_loc_lookup is not None:
                pid_str = str(d["pid"])
                pch = peak_ch[:len(labs)]
                if pid_str in self._target_loc_lookup:
                    ch_tgt = self._target_loc_lookup[pid_str]
                    safe_ch = np.clip(pch, 0, len(ch_tgt) - 1)
                    tgt_loc = ch_tgt[safe_ch]  # (Nf, 3) mm
                else:
                    tgt_loc = xyz[:len(labs)]  # fallback to actual xyz
            else:
                tgt_loc = xyz[:len(labs)]

            # Truncate all arrays to minimum length in case of NPZ inconsistencies
            Nf_actual = min(len(xyz), len(wvf), len(acg), len(labs), len(tgt_loc))
            all_xyz.append(xyz[:Nf_actual])
            all_wvf.append(wvf[:Nf_actual])
            all_acg.append(acg[:Nf_actual]); all_labels.append(labs[:Nf_actual])
            all_target_loc.append(tgt_loc[:Nf_actual])

        self.xyz         = np.concatenate(all_xyz,        axis=0)   # bregma, for cylinder sampling
        self.wvf         = np.concatenate(all_wvf,        axis=0)
        self.acg         = np.concatenate(all_acg,        axis=0)
        self.labels      = np.concatenate(all_labels,     axis=0)
        self.target_locs = np.concatenate(all_target_loc, axis=0)  # (N_all, 3) mm

        # Per-region neuron density (median neurons per mm across probes)
        self.region_density = np.full(n_classes, 30.0, dtype=np.float32)
        for c, densities in region_density_acc.items():
            if densities:
                self.region_density[c] = np.median(densities)
        idx2label = {v: k for k, v in label2idx.items()}
        density_str = ", ".join(f"{idx2label.get(c, c)}:{self.region_density[c]:.0f}"
                                for c in range(n_classes))
        print(f"[SimulatedProbeDataset] Pooled {len(self.xyz):,} neurons from {len(all_xyz)} probes")
        print(f"[SimulatedProbeDataset] Density (neurons/mm): {density_str}")

        # Pre-compute soft labels for all pooled neurons
        self.soft_labels = None
        self.merfish_labels = None
        need_atlas = use_soft_labels or merfish_level
        ba = None
        if need_atlas:
            from iblatlas.atlas import AllenAtlas
            ba = AllenAtlas(25)
        if use_soft_labels:
            print("[SimulatedProbeDataset] Computing atlas soft labels for all pooled neurons …")
            self.soft_labels = bregma_to_soft_labels(self.xyz, label2idx, ba)
            print(f"[SimulatedProbeDataset] Soft labels shape: {self.soft_labels.shape}")
        if merfish_level:
            print(f"[SimulatedProbeDataset] Computing MERFISH {merfish_level} labels for all pooled neurons …")
            self.merfish_labels = bregma_to_merfish_labels(self.xyz, ba, merfish_level)
            if merfish_pca is not None:
                self.merfish_labels = merfish_pca.transform(self.merfish_labels).astype(np.float32)
            print(f"[SimulatedProbeDataset] MERFISH labels shape: {self.merfish_labels.shape}")

    def _sample_virtual_probe(self):
        """Simulate a virtual NP1 probe insertion and assign neurons to channels.

        Returns (neuron_indices, assigned_channels) or (empty, empty) on failure.
        """
        geom = self.geom  # (384, 2) — (x_um, y_um)

        # 1. Random insertion direction (upper hemisphere)
        theta = np.arccos(np.random.uniform(0, 1))
        phi   = np.random.uniform(0, 2 * np.pi)
        d = np.array([np.sin(theta) * np.cos(phi),
                      np.sin(theta) * np.sin(phi),
                      np.cos(theta)], dtype=np.float32)

        # 2. Random anchor from existing neuron positions
        anchor = self.xyz[np.random.randint(len(self.xyz))]

        # 3. Orthonormal frame: d (depth along probe), u (lateral across shank)
        arbitrary = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if np.abs(np.dot(d, arbitrary)) > 0.99:
            arbitrary = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(d, arbitrary)
        u = (u / (np.linalg.norm(u) + 1e-12)).astype(np.float32)

        # 4. Cylinder filter: keep neurons within r_mm of probe axis
        diff = self.xyz - anchor                            # (N_all, 3)
        proj_len = (diff * d).sum(axis=-1)                  # (N_all,) signed depth
        perp = diff - proj_len[:, None] * d                 # (N_all, 3)
        dist = np.linalg.norm(perp, axis=-1)                # (N_all,)
        mask = dist < self.r_mm

        # 5. Probe length limit: 3.84 mm shank + 0.5 mm margin each end
        probe_length_mm = 3.84
        margin_mm = 0.5
        candidate_idx = np.where(mask)[0]
        if len(candidate_idx) == 0:
            return np.array([], dtype=np.intp), np.array([], dtype=np.int32)

        cand_depth = proj_len[candidate_idx]
        med_depth = np.median(cand_depth)
        depth_lo = med_depth - probe_length_mm / 2 - margin_mm
        depth_hi = med_depth + probe_length_mm / 2 + margin_mm
        depth_ok = (proj_len >= depth_lo) & (proj_len <= depth_hi)
        mask = mask & depth_ok

        neuron_idx = np.where(mask)[0]
        if len(neuron_idx) == 0:
            return np.array([], dtype=np.intp), np.array([], dtype=np.int32)

        # 5b. Density-based sub-sampling per region
        cand_labels = self.labels[neuron_idx]
        cand_depth = proj_len[neuron_idx]
        n_classes = len(self.region_density)
        keep = []
        for c in range(n_classes):
            region_mask = cand_labels == c
            if not region_mask.any():
                continue
            region_local_idx = np.where(region_mask)[0]
            region_depths = cand_depth[region_mask]
            extent = max(region_depths.max() - region_depths.min(), 0.1)
            target = max(int(self.region_density[c] * extent), 1)
            if len(region_local_idx) > target:
                keep.append(np.random.choice(region_local_idx, target, replace=False))
            else:
                keep.append(region_local_idx)
        if not keep:
            return np.array([], dtype=np.intp), np.array([], dtype=np.int32)
        keep = np.concatenate(keep)
        neuron_idx = neuron_idx[keep]

        # 6. Project selected neurons into probe frame (mm → µm)
        sel_diff = self.xyz[neuron_idx] - anchor
        sel_depth_um = (sel_diff * d).sum(axis=-1) * 1000.0   # (M,)

        # Align depth so neuron cloud centers on geometry center (~1910 µm)
        geom_y_center = (geom[:, 1].max() + geom[:, 1].min()) / 2.0
        depth_offset = np.median(sel_depth_um) - geom_y_center
        sel_depth_um = sel_depth_um - depth_offset

        # 7. Channel assignment: match by depth, random column
        # NP1 has 2 channels per row (staggered columns). Find nearest row
        # by depth, then randomly pick one of the 2 channels at that depth.
        unique_y = np.unique(geom[:, 1])                       # (192,) sorted
        row_idx = np.abs(sel_depth_um[:, None] - unique_y[None, :]).argmin(axis=1)  # (M,)
        assigned_ch = np.empty(len(neuron_idx), dtype=np.int32)
        for i, ry in enumerate(row_idx):
            y_val = unique_y[ry]
            ch_at_row = np.where(geom[:, 1] == y_val)[0]
            assigned_ch[i] = ch_at_row[np.random.randint(len(ch_at_row))]

        return neuron_idx, assigned_ch

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, _idx: int):
        # Retry until enough neurons are selected
        for _ in range(50):
            neuron_idx, assigned_ch = self._sample_virtual_probe()
            if len(neuron_idx) >= self.min_neurons:
                break

        # Fall back to random selection with random channel assignment
        if len(neuron_idx) < self.min_neurons:
            neuron_idx = np.random.choice(len(self.xyz), self.min_neurons, replace=False)
            assigned_ch = np.random.randint(0, 384, size=self.min_neurons, dtype=np.int32)

        wvf    = self.wvf[neuron_idx].copy()
        acg    = self.acg[neuron_idx]
        labels = self.labels[neuron_idx]
        soft = self.soft_labels[neuron_idx] if self.soft_labels is not None else None
        merfish = self.merfish_labels[neuron_idx] if self.merfish_labels is not None else None
        bregma_xyz = self.target_locs[neuron_idx].astype(np.float32) if self.return_bregma else None

        if self.augment and self.multichan_wvf:
            wvf = augment_multichan_wvf(
                wvf, shift_max=self.wvf_aug_shift,
                dropout_p=self.wvf_aug_dropout,
                noise_sigma=self.wvf_aug_noise)

        if self.augment:
            dropout_arrays = [assigned_ch, wvf, acg, labels]
            if soft is not None:
                dropout_arrays.append(soft)
            if merfish is not None:
                dropout_arrays.append(merfish)
            if bregma_xyz is not None:
                dropout_arrays.append(bregma_xyz)
            result = random_neuron_dropout(*dropout_arrays)
            # Unpack in order
            assigned_ch, wvf, acg, labels = result[0], result[1], result[2], result[3]
            i = 4
            if soft is not None:
                soft = result[i]; i += 1
            if merfish is not None:
                merfish = result[i]; i += 1
            if bregma_xyz is not None:
                bregma_xyz = result[i]

        # Convert assigned channels → probe-relative 3D coords (with jitter)
        probe_xyz = peak_channel_to_probe_xyz(assigned_ch)

        if self.augment:
            probe_xyz = augment_probe_xyz(probe_xyz)

        out = (
            torch.from_numpy(probe_xyz),
            torch.from_numpy(wvf),
            torch.from_numpy(acg),
            torch.from_numpy(labels),
        )
        if soft is not None:
            out = out + (torch.from_numpy(soft),)
        if merfish is not None:
            out = out + (torch.from_numpy(merfish),)
        if bregma_xyz is not None:
            out = out + (torch.from_numpy(bregma_xyz),)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Cell-aggregate dataset (stlfp / stpc)
# ─────────────────────────────────────────────────────────────────────────────

class CellAggregateDataset(Dataset):
    """
    Dataset loading per-probe samples from cell_aggregates (pqt + stlfp/stpc).

    Groups neurons by ``pid``; each __getitem__ returns one probe's neurons.
    Returns ``(probe_xyz, feature, labels[, soft][, merfish][, bregma])``.

    Args:
        pqt_path:      Path to good_clusters.pqt
        feature_path:  Path to good_stlfp.npy or good_stpc.npy
        feature_type:  "stlfp" or "stpc"
        label2idx:     Cosmos label → int mapping
        augment:       Whether to apply augmentation (dropout, jitter, flip)
        return_bregma: Whether to append bregma XYZ to output tuple
        pids:          Optional list of PIDs to include (for train/val split)
        channels_pqt:  Path to channels.pqt for per-channel target locations
                       (avoids leaking actual neuron coords as target_loc)
    """
    def __init__(self, pqt_path: str | Path, feature_path: str | Path,
                 feature_type: str, label2idx: dict[str, int],
                 augment: bool = True, return_bregma: bool = False,
                 pids: list | None = None,
                 channels_pqt: str | Path | None = None):
        import pandas as pd

        self.label2idx = label2idx
        self.augment = augment
        self.return_bregma = return_bregma
        self.feature_type = feature_type
        self.use_soft_labels = False
        self.merfish_level = None
        self.merfish_pca = None
        self.ba = None

        from iblatlas.regions import BrainRegions
        self.br = BrainRegions()

        # Load data
        df = pd.read_parquet(pqt_path)
        features_all = np.load(feature_path)
        assert len(df) == len(features_all), (
            f"pqt rows ({len(df)}) != feature rows ({len(features_all)})")

        # Store per-neuron arrays
        self.channels = df["channels"].values.astype(np.int32)
        self.acronyms = df["acronym"].values.astype(str)
        # x, y, z in the pqt are actual Allen CCF coords (metres → mm)
        # Used only for soft/merfish label lookup, NOT as target_loc
        self.bregma_xyz = np.stack(
            [df["x"].values, df["y"].values, df["z"].values], axis=-1
        ).astype(np.float32) * 1e3  # m → mm
        self.features = features_all.astype(np.float32)
        self.all_pids = df["pid"].values.astype(str)

        # Per-channel target locations from channels.pqt (estimated, not actual)
        self.target_loc = None
        if channels_pqt is not None:
            ch_df = pd.read_parquet(channels_pqt,
                                    columns=["x_target", "y_target", "z_target"])
            self.target_loc = {}
            for pid, grp in ch_df.groupby(level="pid"):
                coords = grp[["x_target", "y_target", "z_target"]].values.astype(np.float32) * 1e3  # m → mm
                self.target_loc[str(pid)] = coords

        # Group by pid → list of row indices
        unique_pids = np.unique(self.all_pids)
        if pids is not None:
            pid_set = set(str(p) for p in pids)
            unique_pids = [p for p in unique_pids if p in pid_set]
        self.probe_pids = list(unique_pids)
        self.pid_to_indices = {
            pid: np.where(self.all_pids == pid)[0]
            for pid in self.probe_pids
        }
        print(f"[CellAggregateDataset] {len(self.probe_pids)} probes, "
              f"{sum(len(v) for v in self.pid_to_indices.values()):,} neurons, "
              f"feature_type={feature_type}")

    def __len__(self) -> int:
        return len(self.probe_pids)

    def __getitem__(self, idx: int):
        pid = self.probe_pids[idx]
        indices = self.pid_to_indices[pid]

        feature = self.features[indices].copy()
        channels = self.channels[indices].copy()
        acronyms = self.acronyms[indices]
        bregma = self.bregma_xyz[indices].copy()

        # Cosmos labels
        labels = acronym_to_cosmos_idx(acronyms, self.label2idx, self.br)

        N = len(labels)

        # Pad tiny probes so the U-Net always gets >= 20 neurons
        MIN_N = 20
        if N < MIN_N and N > 0:
            rep = int(np.ceil(MIN_N / N))
            feature = np.tile(feature, (rep, 1))[:MIN_N]
            channels = np.tile(channels, rep)[:MIN_N]
            bregma = np.tile(bregma, (rep, 1))[:MIN_N]
            labels = np.tile(labels, rep)[:MIN_N]

        # Soft labels (computed before dropout)
        soft_labels = None
        if self.use_soft_labels:
            soft_labels = bregma_to_soft_labels(bregma, self.label2idx, self.ba)

        merfish_labels = None
        if self.merfish_level:
            merfish_labels = bregma_to_merfish_labels(bregma, self.ba, self.merfish_level)
            if self.merfish_pca is not None:
                merfish_labels = self.merfish_pca.transform(merfish_labels).astype(np.float32)

        if self.augment:
            dropout_arrays = [channels, bregma, feature, labels]
            if soft_labels is not None:
                dropout_arrays.append(soft_labels)
            if merfish_labels is not None:
                dropout_arrays.append(merfish_labels)
            result = random_neuron_dropout(*dropout_arrays)
            i = 0
            channels, bregma, feature, labels = result[0], result[1], result[2], result[3]
            i = 4
            if soft_labels is not None:
                soft_labels = result[i]; i += 1
            if merfish_labels is not None:
                merfish_labels = result[i]; i += 1

        # Probe-relative coordinates from peak channel
        probe_xyz = peak_channel_to_probe_xyz(channels)
        if self.augment:
            probe_xyz = augment_probe_xyz(probe_xyz)

        out = (
            torch.from_numpy(probe_xyz),
            torch.from_numpy(feature),
            torch.from_numpy(labels),
        )
        if soft_labels is not None:
            out = out + (torch.from_numpy(soft_labels),)
        if merfish_labels is not None:
            out = out + (torch.from_numpy(merfish_labels),)
        if self.return_bregma:
            # Use per-channel target locations (estimated) if available,
            # otherwise fall back to actual xyz
            if self.target_loc is not None and pid in self.target_loc:
                ch_targets = self.target_loc[pid]  # (n_channels, 3) mm
                safe_ch = np.clip(channels, 0, len(ch_targets) - 1)
                target_xyz = ch_targets[safe_ch]  # (N, 3) mm
            else:
                target_xyz = bregma
            out = out + (torch.from_numpy(target_xyz),)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Target-only dataset (no physiology features)
# ─────────────────────────────────────────────────────────────────────────────

class TargetOnlyDataset(Dataset):
    """
    Minimal dataset for the target_only baseline.
    Returns ``(probe_xyz, labels[, soft][, merfish], bregma)``.
    No physiology features are loaded.
    """
    def __init__(self, pqt_path: str | Path, label2idx: dict[str, int],
                 augment: bool = True, pids: list | None = None,
                 channels_pqt: str | Path | None = None):
        import pandas as pd

        self.label2idx = label2idx
        self.augment = augment
        self.use_soft_labels = False
        self.merfish_level = None
        self.merfish_pca = None
        self.ba = None

        from iblatlas.regions import BrainRegions
        self.br = BrainRegions()

        df = pd.read_parquet(pqt_path)
        self.channels = df["channels"].values.astype(np.int32)
        self.acronyms = df["acronym"].values.astype(str)
        self.bregma_xyz = np.stack(
            [df["x"].values, df["y"].values, df["z"].values], axis=-1
        ).astype(np.float32) * 1e3
        self.all_pids = df["pid"].values.astype(str)

        self.target_loc = None
        if channels_pqt is not None:
            ch_df = pd.read_parquet(channels_pqt,
                                    columns=["x_target", "y_target", "z_target"])
            self.target_loc = {}
            for pid, grp in ch_df.groupby(level="pid"):
                coords = grp[["x_target", "y_target", "z_target"]].values.astype(np.float32) * 1e3
                self.target_loc[str(pid)] = coords

        unique_pids = np.unique(self.all_pids)
        if pids is not None:
            pid_set = set(str(p) for p in pids)
            unique_pids = [p for p in unique_pids if p in pid_set]
        self.probe_pids = list(unique_pids)
        self.pid_to_indices = {
            pid: np.where(self.all_pids == pid)[0]
            for pid in self.probe_pids
        }
        print(f"[TargetOnlyDataset] {len(self.probe_pids)} probes, "
              f"{sum(len(v) for v in self.pid_to_indices.values()):,} neurons")

    def __len__(self) -> int:
        return len(self.probe_pids)

    def __getitem__(self, idx: int):
        pid = self.probe_pids[idx]
        indices = self.pid_to_indices[pid]

        channels = self.channels[indices].copy()
        acronyms = self.acronyms[indices]
        bregma = self.bregma_xyz[indices].copy()
        labels = acronym_to_cosmos_idx(acronyms, self.label2idx, self.br)

        N = len(labels)
        MIN_N = 20
        if N < MIN_N and N > 0:
            rep = int(np.ceil(MIN_N / N))
            channels = np.tile(channels, rep)[:MIN_N]
            bregma = np.tile(bregma, (rep, 1))[:MIN_N]
            labels = np.tile(labels, rep)[:MIN_N]

        soft_labels = None
        if self.use_soft_labels:
            soft_labels = bregma_to_soft_labels(bregma, self.label2idx, self.ba)

        merfish_labels = None
        if self.merfish_level:
            merfish_labels = bregma_to_merfish_labels(bregma, self.ba, self.merfish_level)
            if self.merfish_pca is not None:
                merfish_labels = self.merfish_pca.transform(merfish_labels).astype(np.float32)

        if self.augment:
            arrs = [channels, bregma, labels]
            if soft_labels is not None:
                arrs.append(soft_labels)
            if merfish_labels is not None:
                arrs.append(merfish_labels)
            result = random_neuron_dropout(*arrs)
            channels, bregma, labels = result[0], result[1], result[2]
            i = 3
            if soft_labels is not None:
                soft_labels = result[i]; i += 1
            if merfish_labels is not None:
                merfish_labels = result[i]; i += 1

        probe_xyz = peak_channel_to_probe_xyz(channels)
        if self.augment:
            probe_xyz = augment_probe_xyz(probe_xyz)

        out = (
            torch.from_numpy(probe_xyz),
            torch.from_numpy(labels),
        )
        if soft_labels is not None:
            out = out + (torch.from_numpy(soft_labels),)
        if merfish_labels is not None:
            out = out + (torch.from_numpy(merfish_labels),)

        # Target location (estimated from channels.pqt) — always last
        if self.target_loc is not None and pid in self.target_loc:
            ch_targets = self.target_loc[pid]
            safe_ch = np.clip(channels, 0, len(ch_targets) - 1)
            target_xyz = ch_targets[safe_ch]
        else:
            target_xyz = bregma
        out = out + (torch.from_numpy(target_xyz),)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Combined dataset (wvf + acg + stlfp + stpc)
# ─────────────────────────────────────────────────────────────────────────────

class CombinedDataset(Dataset):
    """
    Dataset combining NPZ (wvf + acg) with cell_aggregates (stlfp + stpc).

    Neurons are row-aligned between the pqt and NPZ files (verified empirically).
    Returns ``(probe_xyz, wvf, acg, stlfp, stpc, labels[, soft][, merfish][, bregma])``.
    """
    def __init__(self, pqt_path: str | Path, npz_dir: str | Path,
                 stlfp_path: str | Path, stpc_path: str | Path,
                 label2idx: dict[str, int],
                 augment: bool = True, return_bregma: bool = False,
                 pids: list | None = None,
                 channels_pqt: str | Path | None = None,
                 use_nemo_augs: bool = False,
                 nemo_aug_cfg: dict | None = None,
                 latent_npz: str | Path | None = None):
        import pandas as pd

        self.label2idx = label2idx
        self.augment = augment
        self.return_bregma = return_bregma
        self.use_soft_labels = False
        self.merfish_level = None
        self.merfish_pca = None
        self.ba = None
        self.use_nemo_augs = use_nemo_augs
        self.nemo_aug_cfg = nemo_aug_cfg or NEMO_AUG_DEFAULTS
        self.npz_dir = Path(npz_dir)

        # Precomputed stage-1 latents (see load_latents_lookup).
        self.lat_map = None
        self.wvf_lat_all = None
        self.acg_lat_all = None
        if latent_npz is not None:
            self.lat_map, self.wvf_lat_all, self.acg_lat_all = load_latents_lookup(str(latent_npz))

        from iblatlas.regions import BrainRegions
        self.br = BrainRegions()

        # Load cell aggregate data
        df = pd.read_parquet(pqt_path)
        self.stlfp_all = np.load(stlfp_path).astype(np.float32)
        self.stpc_all = np.load(stpc_path).astype(np.float32)
        assert len(df) == len(self.stlfp_all) == len(self.stpc_all)

        self.channels = df["channels"].values.astype(np.int32)
        self.acronyms = df["acronym"].values.astype(str)
        self.bregma_xyz = np.stack(
            [df["x"].values, df["y"].values, df["z"].values], axis=-1
        ).astype(np.float32) * 1e3  # m → mm
        self.all_pids = df["pid"].values.astype(str)

        # Per-channel target locations from channels.pqt (estimated, not actual)
        self.target_loc = None
        if channels_pqt is not None:
            ch_df = pd.read_parquet(channels_pqt,
                                    columns=["x_target", "y_target", "z_target"])
            self.target_loc = {}
            for pid, grp in ch_df.groupby(level="pid"):
                coords = grp[["x_target", "y_target", "z_target"]].values.astype(np.float32) * 1e3
                self.target_loc[str(pid)] = coords

        # Group by pid — only keep probes that have NPZ files
        unique_pids = np.unique(self.all_pids)
        if pids is not None:
            pid_set = set(str(p) for p in pids)
            unique_pids = [p for p in unique_pids if p in pid_set]
        self.probe_pids = [p for p in unique_pids
                           if (self.npz_dir / f"{p}_wvf_3dacg.npz").exists()]
        if self.lat_map is not None:
            lat_pids = {k[0] for k in self.lat_map.keys()}
            before = len(self.probe_pids)
            self.probe_pids = [p for p in self.probe_pids if p in lat_pids]
            if before != len(self.probe_pids):
                print(f"[CombinedDataset] dropped {before - len(self.probe_pids)} "
                      f"probes without latents")
        self.pid_to_indices = {
            pid: np.where(self.all_pids == pid)[0]
            for pid in self.probe_pids
        }
        print(f"[CombinedDataset] {len(self.probe_pids)} probes, "
              f"{sum(len(v) for v in self.pid_to_indices.values()):,} neurons")

    def __len__(self) -> int:
        return len(self.probe_pids)

    def __getitem__(self, idx: int):
        pid = self.probe_pids[idx]
        indices = self.pid_to_indices[pid]
        N = len(indices)

        # Load stlfp/stpc from cell aggregates
        stlfp = self.stlfp_all[indices].copy()
        stpc = self.stpc_all[indices].copy()

        # Load wvf/acg from NPZ
        npz_path = self.npz_dir / f"{pid}_wvf_3dacg.npz"
        data = np.load(npz_path, allow_pickle=True)
        peak_ch = data["peak_channel"].astype(np.int32)

        if self.lat_map is not None:
            # Replace raw wvf/acg with (pid, cluster_id)-keyed precomputed latents.
            cids = data["cluster_ids"].astype(np.int64)
            rows = np.array([self.lat_map.get((pid, int(c)), -1) for c in cids],
                            dtype=np.int64)
            ok = rows >= 0
            if not ok.all():
                # Within-pid cluster ids that miss the latent index — drop them
                # and re-align all per-pid arrays. (Should be rare; the 3 missing
                # pids are already filtered out at __init__.)
                rows = rows[ok]
                peak_ch = peak_ch[ok]
                stlfp = stlfp[ok]; stpc = stpc[ok]
                # Also realign per-pqt arrays for this probe
                indices = indices[ok]
                N = len(rows)
            wvf = self.wvf_lat_all[rows]
            acg = self.acg_lat_all[rows]
        else:
            wvf_raw = data["mean_waveforms"]
            WVF_ALLCH = (128, 40)
            if wvf_raw.dtype == object:
                wvf = np.zeros((N, *WVF_ALLCH), dtype=np.float32)
                for i, w in enumerate(wvf_raw):
                    w = np.nan_to_num(np.asarray(w, dtype=np.float32), nan=0.0)
                    if w.shape == WVF_ALLCH:
                        wvf[i] = w
            else:
                wvf = np.nan_to_num(wvf_raw.astype(np.float32), nan=0.0)
                if wvf.shape[1:] != WVF_ALLCH:
                    wvf = np.zeros((N, *WVF_ALLCH), dtype=np.float32)
            wvf = select_best_channel(wvf)
            wvf = normalize_waveforms(wvf)
            wvf = peak_align_waveforms(wvf)

            acg_raw = data["acg_3d"]
            if acg_raw.dtype == object:
                acg_list = [np.asarray(a, np.float32) for a in acg_raw]
                try:
                    acg = np.stack(acg_list)
                except ValueError:
                    ref = (10, 201)
                    acg = np.zeros((N, *ref), dtype=np.float32)
                    for i, a in enumerate(acg_list):
                        h, w = min(a.shape[0], ref[0]), min(a.shape[1], ref[1])
                        acg[i, :h, :w] = a[:h, :w]
            else:
                acg = acg_raw.astype(np.float32)
            acg = half_acg(acg)

        channels = self.channels[indices].copy()
        acronyms = self.acronyms[indices]
        bregma = self.bregma_xyz[indices].copy()
        labels = acronym_to_cosmos_idx(acronyms, self.label2idx, self.br)

        # Pad tiny probes
        MIN_N = 20
        if N < MIN_N and N > 0:
            rep = int(np.ceil(MIN_N / N))
            wvf = np.tile(wvf, (rep,) + (1,) * (wvf.ndim - 1))[:MIN_N]
            acg = np.tile(acg, (rep,) + (1,) * (acg.ndim - 1))[:MIN_N]
            stlfp = np.tile(stlfp, (rep, 1))[:MIN_N]
            stpc = np.tile(stpc, (rep, 1))[:MIN_N]
            channels = np.tile(channels, rep)[:MIN_N]
            bregma = np.tile(bregma, (rep, 1))[:MIN_N]
            labels = np.tile(labels, rep)[:MIN_N]

        soft_labels = None
        if self.use_soft_labels:
            soft_labels = bregma_to_soft_labels(bregma, self.label2idx, self.ba)

        merfish_labels = None
        if self.merfish_level:
            merfish_labels = bregma_to_merfish_labels(bregma, self.ba, self.merfish_level)
            if self.merfish_pca is not None:
                merfish_labels = self.merfish_pca.transform(merfish_labels).astype(np.float32)

        # NEMO augmentations operate on raw wvf/acg tensors; skip in latent mode.
        if self.augment and self.use_nemo_augs and self.lat_map is None:
            wvf, acg, stpc = apply_nemo_augs(wvf, acg, stpc, self.nemo_aug_cfg)

        if self.augment:
            arrs = [channels, bregma, wvf, acg, stlfp, stpc, labels]
            if soft_labels is not None:
                arrs.append(soft_labels)
            if merfish_labels is not None:
                arrs.append(merfish_labels)
            result = random_neuron_dropout(*arrs)
            channels, bregma, wvf, acg, stlfp, stpc, labels = result[:7]
            i = 7
            if soft_labels is not None:
                soft_labels = result[i]; i += 1
            if merfish_labels is not None:
                merfish_labels = result[i]; i += 1

        probe_xyz = peak_channel_to_probe_xyz(channels)
        if self.augment:
            probe_xyz = augment_probe_xyz(probe_xyz)

        out = (
            torch.from_numpy(probe_xyz),
            torch.from_numpy(wvf),
            torch.from_numpy(acg),
            torch.from_numpy(stlfp),
            torch.from_numpy(stpc),
            torch.from_numpy(labels),
        )
        if soft_labels is not None:
            out = out + (torch.from_numpy(soft_labels),)
        if merfish_labels is not None:
            out = out + (torch.from_numpy(merfish_labels),)
        if self.return_bregma:
            if self.target_loc is not None and pid in self.target_loc:
                ch_targets = self.target_loc[pid]
                safe_ch = np.clip(channels, 0, len(ch_targets) - 1)
                target_xyz = ch_targets[safe_ch]
            else:
                target_xyz = bregma
            out = out + (torch.from_numpy(target_xyz),)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Simulated combined dataset (wvf+ACG from NPZ + stPC/stLFP from cell_aggregates)
# ─────────────────────────────────────────────────────────────────────────────

class SimulatedCombinedDataset(SimulatedProbeDataset):
    """
    Like SimulatedProbeDataset but also pools per-neuron stPC (and stLFP)
    features from cell_aggregates, aligned row-by-row to the NPZ neurons.
    Output tuple matches CombinedDataset:
        (probe_xyz, wvf, acg, stlfp, stpc, labels[, soft][, merfish][, bregma])

    Alignment requirement (verified empirically by CombinedDataset): for each
    pid, the pqt rows for that pid are in the same order as the NPZ neurons.
    Probes where the row counts disagree are truncated to the shorter length.
    """
    # NOTE: This deliberately re-implements the NPZ pooling loop from
    # SimulatedProbeDataset so we can pool per-pid stpc/stlfp slices in lockstep.
    # Cylinder sampling, soft-label/MERFISH precompute, and __getitem__ logic
    # are inherited (overridden below for the extended tuple).
    def __init__(self, npz_dir: str | Path, label2idx: dict[str, int],
                 pqt_path: str | Path,
                 stlfp_path: str | Path, stpc_path: str | Path,
                 r_mm: float = 0.5, min_neurons: int = 20,
                 n_samples: int = 2000, augment: bool = True,
                 files: list | None = None, use_soft_labels: bool = False,
                 return_bregma: bool = False, merfish_level: str | None = None,
                 channels_pqt: str | Path | None = None,
                 merfish_pca=None, multichan_wvf: bool = False,
                 wvf_aug_shift: int = 2,
                 wvf_aug_dropout: float = 0.075,
                 wvf_aug_noise: float = 0.02,
                 drop_root: bool = False,
                 use_nemo_augs: bool = False,
                 nemo_aug_cfg: dict | None = None,
                 latent_npz: str | Path | None = None):
        import pandas as pd

        # Hyperparameters copied from base class
        self.r_mm = r_mm
        self.min_neurons = min_neurons
        self.n_samples = n_samples
        self.augment = augment
        self.label2idx = label2idx
        self.use_soft_labels = use_soft_labels
        self.return_bregma = return_bregma
        self.merfish_level = merfish_level
        self.multichan_wvf = multichan_wvf
        self.wvf_aug_shift = wvf_aug_shift
        self.wvf_aug_dropout = wvf_aug_dropout
        self.wvf_aug_noise = wvf_aug_noise
        self.drop_root = drop_root
        self.use_nemo_augs = use_nemo_augs
        self.nemo_aug_cfg = nemo_aug_cfg or NEMO_AUG_DEFAULTS

        # Precomputed stage-1 latents (see load_latents_lookup).
        self.lat_map = None
        self.wvf_lat_all = None
        self.acg_lat_all = None
        if latent_npz is not None:
            self.lat_map, self.wvf_lat_all, self.acg_lat_all = load_latents_lookup(str(latent_npz))
            if multichan_wvf:
                raise ValueError("latent_npz is incompatible with multichan_wvf=True")
        from iblatlas.regions import BrainRegions
        self.br = BrainRegions()

        # Per-channel target locations from channels.pqt (estimated, not actual)
        self._target_loc_lookup = None
        if channels_pqt is not None:
            ch_df = pd.read_parquet(channels_pqt, columns=["x_target", "y_target", "z_target"])
            self._target_loc_lookup = {}
            for pid, grp in ch_df.groupby(level="pid"):
                coords = grp[["x_target", "y_target", "z_target"]].values.astype(np.float32) * 1e3
                self._target_loc_lookup[pid] = coords

        # Cache NP1 channel geometry for virtual probe simulation
        self.geom = get_np1_geometry()

        # Load cell-aggregate pqt + stpc/stlfp arrays
        df = pd.read_parquet(pqt_path)
        stlfp_all = np.load(stlfp_path).astype(np.float32)
        stpc_all  = np.load(stpc_path).astype(np.float32)
        assert len(df) == len(stlfp_all) == len(stpc_all), (
            f"pqt rows ({len(df)}) != stlfp/stpc rows "
            f"({len(stlfp_all)}/{len(stpc_all)})")
        all_pids_pqt = df["pid"].values.astype(str)
        pid_to_pqt_idx = {pid: np.where(all_pids_pqt == pid)[0]
                           for pid in np.unique(all_pids_pqt)}

        # Restrict NPZ files to those that also have a pqt entry.
        if files is None:
            files = sorted(Path(npz_dir).glob("*_wvf_3dacg.npz"))
        files = [f for f in files
                 if f.stem.replace("_wvf_3dacg", "") in pid_to_pqt_idx]
        if self.lat_map is not None:
            lat_pids = {k[0] for k in self.lat_map.keys()}
            before = len(files)
            files = [f for f in files
                     if f.stem.replace("_wvf_3dacg", "") in lat_pids]
            if before != len(files):
                print(f"[SimulatedCombinedDataset] dropped {before - len(files)} "
                      f"probes without latents")

        # Pool everything (mirrors SimulatedProbeDataset, plus stpc/stlfp).
        from collections import defaultdict
        region_density_acc = defaultdict(list)
        n_classes = len(label2idx)
        all_xyz, all_wvf, all_acg, all_labels = [], [], [], []
        all_stpc, all_stlfp, all_target_loc = [], [], []
        WVF_ALLCH = (128, 40)
        for f in files:
            if not has_valid_waveforms(f):
                continue
            d = np.load(f, allow_pickle=True)
            xyz  = d["xyz"].astype(np.float32) * 1e3
            acro = d["acronym"]
            Nf   = len(xyz)

            pid_str = f.stem.replace("_wvf_3dacg", "")
            if self.lat_map is not None:
                # Per-(pid, cluster_id) latent lookup; rows missing in latent are dropped.
                cids = d["cluster_ids"].astype(np.int64)
                rows = np.array([self.lat_map.get((pid_str, int(c)), -1) for c in cids],
                                dtype=np.int64)
                keep = rows >= 0
                wvf = self.wvf_lat_all[rows[keep]]
                acg = self.acg_lat_all[rows[keep]]
                if not keep.all():
                    xyz = xyz[keep]; acro = acro[keep]
                    Nf = int(keep.sum())
            else:
                wvf_raw = d["mean_waveforms"]
                if wvf_raw.dtype == object:
                    wvf = np.zeros((Nf, *WVF_ALLCH), dtype=np.float32)
                    for i, w in enumerate(wvf_raw):
                        w = np.nan_to_num(np.asarray(w, np.float32), nan=0.0)
                        if w.shape == WVF_ALLCH:
                            wvf[i] = w
                else:
                    wvf = np.nan_to_num(wvf_raw.astype(np.float32), nan=0.0)
                    if wvf.shape[1:] != WVF_ALLCH:
                        wvf = np.zeros((Nf, *WVF_ALLCH), dtype=np.float32)
                if self.multichan_wvf:
                    wvf = normalize_waveforms_multichan(wvf)
                    wvf = peak_align_waveforms_multichan(wvf)
                else:
                    wvf = select_best_channel(wvf)
                    wvf = normalize_waveforms(wvf)
                    wvf = peak_align_waveforms(wvf)

                acg_raw = d["acg_3d"]
                if acg_raw.dtype == object:
                    acg_list = [np.asarray(a, np.float32) for a in acg_raw]
                    try:
                        acg = np.stack(acg_list)
                    except ValueError:
                        ref = (10, 201)
                        acg = np.zeros((Nf, *ref), dtype=np.float32)
                        for i, a in enumerate(acg_list):
                            h, w = min(a.shape[0], ref[0]), min(a.shape[1], ref[1])
                            acg[i, :h, :w] = a[:h, :w]
                else:
                    acg = acg_raw.astype(np.float32)
                acg = half_acg(acg)

            labs = acronym_to_cosmos_idx(acro, label2idx, self.br)
            peak_ch = d["peak_channel"].astype(np.int32)
            if self.lat_map is not None:
                # peak_ch must be filtered the same way as wvf/acg above
                peak_ch = peak_ch[keep]

            # Look up matching pqt rows for this pid (truncate to NPZ length)
            pqt_idx = pid_to_pqt_idx[pid_str]
            if self.lat_map is not None:
                # NPZ, latent, and pqt rows are 1:1 in NPZ order per pid.
                # Apply the same `keep` mask so stpc/stlfp align to the kept neurons.
                L = min(len(keep), len(pqt_idx))
                pqt_idx = pqt_idx[:L][keep[:L]]
            n_align = min(Nf, len(pqt_idx))
            stpc_p  = stpc_all[pqt_idx[:n_align]]
            stlfp_p = stlfp_all[pqt_idx[:n_align]]
            if n_align < Nf:
                xyz, wvf, acg, labs, peak_ch = (
                    xyz[:n_align], wvf[:n_align], acg[:n_align],
                    labs[:n_align], peak_ch[:n_align])
                acro = acro[:n_align]

            if self.drop_root:
                cosmos = self.br.acronym2acronym(np.asarray(acro).astype(str), mapping="Cosmos")
                keep = cosmos != "root"
                if not keep.all():
                    K = min(len(keep), len(xyz), len(wvf), len(acg), len(labs),
                            len(peak_ch), len(stpc_p), len(stlfp_p))
                    keep_k = keep[:K]
                    xyz = xyz[:K][keep_k]; wvf = wvf[:K][keep_k]
                    acg = acg[:K][keep_k]; labs = labs[:K][keep_k]
                    peak_ch = peak_ch[:K][keep_k]
                    stpc_p = stpc_p[:K][keep_k]; stlfp_p = stlfp_p[:K][keep_k]

            # Per-region density (for cylinder sub-sampling)
            dv = xyz[:len(labs), 2]
            for c in range(n_classes):
                rmask = labs == c
                if rmask.sum() < 2:
                    continue
                extent = dv[rmask].max() - dv[rmask].min()
                if extent > 0.05:
                    region_density_acc[c].append(float(rmask.sum()) / extent)

            # Per-neuron target_loc from channels.pqt (or fallback to xyz)
            if self._target_loc_lookup is not None:
                pch = peak_ch[:len(labs)]
                if pid_str in self._target_loc_lookup:
                    ch_tgt = self._target_loc_lookup[pid_str]
                    safe_ch = np.clip(pch, 0, len(ch_tgt) - 1)
                    tgt_loc = ch_tgt[safe_ch]
                else:
                    tgt_loc = xyz[:len(labs)]
            else:
                tgt_loc = xyz[:len(labs)]

            Nf_actual = min(len(xyz), len(wvf), len(acg), len(labs),
                            len(tgt_loc), len(stpc_p), len(stlfp_p))
            all_xyz.append(xyz[:Nf_actual]);   all_wvf.append(wvf[:Nf_actual])
            all_acg.append(acg[:Nf_actual]);   all_labels.append(labs[:Nf_actual])
            all_stpc.append(stpc_p[:Nf_actual]); all_stlfp.append(stlfp_p[:Nf_actual])
            all_target_loc.append(tgt_loc[:Nf_actual])

        self.xyz         = np.concatenate(all_xyz, axis=0)
        self.wvf         = np.concatenate(all_wvf, axis=0)
        self.acg         = np.concatenate(all_acg, axis=0)
        self.labels      = np.concatenate(all_labels, axis=0)
        self.stpc        = np.concatenate(all_stpc, axis=0)
        self.stlfp       = np.concatenate(all_stlfp, axis=0)
        self.target_locs = np.concatenate(all_target_loc, axis=0)

        # Per-region density (median across probes), used by _sample_virtual_probe
        self.region_density = np.full(n_classes, 30.0, dtype=np.float32)
        for c, densities in region_density_acc.items():
            if densities:
                self.region_density[c] = np.median(densities)
        idx2label = {v: k for k, v in label2idx.items()}
        density_str = ", ".join(f"{idx2label.get(c, c)}:{self.region_density[c]:.0f}"
                                for c in range(n_classes))
        print(f"[SimulatedCombinedDataset] Pooled {len(self.xyz):,} neurons "
              f"from {len(all_xyz)} probes (with stPC/stLFP)")
        print(f"[SimulatedCombinedDataset] Density (neurons/mm): {density_str}")
        print(f"[SimulatedCombinedDataset] stPC: {self.stpc.shape}  "
              f"stLFP: {self.stlfp.shape}")

        # Pre-compute soft / MERFISH labels for the pooled neurons
        self.soft_labels = None
        self.merfish_labels = None
        need_atlas = use_soft_labels or merfish_level
        ba = None
        if need_atlas:
            from iblatlas.atlas import AllenAtlas
            ba = AllenAtlas(25)
        if use_soft_labels:
            print("[SimulatedCombinedDataset] Computing atlas soft labels …")
            self.soft_labels = bregma_to_soft_labels(self.xyz, label2idx, ba)
        if merfish_level:
            print(f"[SimulatedCombinedDataset] Computing MERFISH {merfish_level} labels …")
            self.merfish_labels = bregma_to_merfish_labels(self.xyz, ba, merfish_level)
            if merfish_pca is not None:
                self.merfish_labels = merfish_pca.transform(self.merfish_labels).astype(np.float32)

    def __getitem__(self, _idx: int):
        # Sample neurons via the inherited cylinder logic, then assemble the
        # CombinedDataset-shaped tuple.
        for _ in range(50):
            neuron_idx, assigned_ch = self._sample_virtual_probe()
            if len(neuron_idx) >= self.min_neurons:
                break
        if len(neuron_idx) < self.min_neurons:
            neuron_idx = np.random.choice(len(self.xyz), self.min_neurons, replace=False)
            assigned_ch = np.random.randint(0, 384, size=self.min_neurons, dtype=np.int32)

        wvf    = self.wvf[neuron_idx].copy()
        acg    = self.acg[neuron_idx]
        stpc   = self.stpc[neuron_idx]
        stlfp  = self.stlfp[neuron_idx]
        labels = self.labels[neuron_idx]
        soft   = self.soft_labels[neuron_idx] if self.soft_labels is not None else None
        merfish = self.merfish_labels[neuron_idx] if self.merfish_labels is not None else None
        bregma_xyz = self.target_locs[neuron_idx].astype(np.float32) if self.return_bregma else None

        if self.augment and self.multichan_wvf:
            wvf = augment_multichan_wvf(
                wvf, shift_max=self.wvf_aug_shift,
                dropout_p=self.wvf_aug_dropout,
                noise_sigma=self.wvf_aug_noise)

        # NEMO augmentations operate on raw wvf/acg shapes; skip in latent mode.
        if self.augment and self.use_nemo_augs and self.lat_map is None:
            wvf, acg, stpc = apply_nemo_augs(wvf, acg, stpc, self.nemo_aug_cfg)

        if self.augment:
            arrs = [assigned_ch, wvf, acg, stpc, stlfp, labels]
            if soft is not None:    arrs.append(soft)
            if merfish is not None: arrs.append(merfish)
            if bregma_xyz is not None: arrs.append(bregma_xyz)
            res = random_neuron_dropout(*arrs)
            assigned_ch, wvf, acg, stpc, stlfp, labels = res[0], res[1], res[2], res[3], res[4], res[5]
            i = 6
            if soft is not None:    soft = res[i]; i += 1
            if merfish is not None: merfish = res[i]; i += 1
            if bregma_xyz is not None: bregma_xyz = res[i]

        probe_xyz = peak_channel_to_probe_xyz(assigned_ch)
        if self.augment:
            probe_xyz = augment_probe_xyz(probe_xyz)

        out = (
            torch.from_numpy(probe_xyz),
            torch.from_numpy(wvf),
            torch.from_numpy(acg),
            torch.from_numpy(stlfp),
            torch.from_numpy(stpc),
            torch.from_numpy(labels),
        )
        if soft is not None:    out = out + (torch.from_numpy(soft),)
        if merfish is not None: out = out + (torch.from_numpy(merfish),)
        if bregma_xyz is not None: out = out + (torch.from_numpy(bregma_xyz),)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# Mixed dataset
# ─────────────────────────────────────────────────────────────────────────────

class MixedDataset(Dataset):
    """
    At each __getitem__, samples from real or simulated dataset with
    probability (1 - p_sim) and p_sim respectively.
    """
    def __init__(self, real_ds: RealProbeDataset,
                 sim_ds: SimulatedProbeDataset,
                 p_sim: float = 0.5, total_samples: int = 2000):
        self.real_ds = real_ds
        self.sim_ds  = sim_ds
        self.p_sim   = p_sim
        self.total   = total_samples

    def __len__(self) -> int:
        return self.total

    def __getitem__(self, idx: int):
        if random.random() < self.p_sim:
            return self.sim_ds[np.random.randint(len(self.sim_ds))]
        else:
            return self.real_ds[np.random.randint(len(self.real_ds))]


# ─────────────────────────────────────────────────────────────────────────────
# Smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    NPZ_DIR = Path("/mnt/home/hyu10/ceph/ephys-atlas/wvf_3dacg")

    print("Building label mapping …")
    label2idx = build_label_mapping(NPZ_DIR)
    print(f"  {len(label2idx)} Cosmos regions: {sorted(label2idx.keys())}")

    print("\nTesting RealProbeDataset …")
    real_ds = RealProbeDataset(NPZ_DIR, label2idx, augment=True)
    print(f"  {len(real_ds)} probes")
    p, wvf, acg, labels = real_ds[0]
    print(f"  p={p.shape}, wvf={wvf.shape}, acg={acg.shape}, labels={labels.shape}")
    print(f"  unique Cosmos labels: {labels.unique().tolist()}")

    print("\nTesting SimulatedProbeDataset …")
    sim_ds = SimulatedProbeDataset(NPZ_DIR, label2idx, augment=True)
    p, wvf, acg, labels = sim_ds[0]
    print(f"  p={p.shape}, wvf={wvf.shape}, acg={acg.shape}, labels={labels.shape}")
    print(f"  unique Cosmos labels: {labels.unique().tolist()}")

    print("\nAll dataset checks passed.")
