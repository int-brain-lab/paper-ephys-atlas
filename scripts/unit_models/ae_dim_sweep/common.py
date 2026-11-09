"""Shared helpers for the autoencoder latent-dimension sweep (the code-size table and the
reconstruction numbers of the unit-model validation figure).

Data, split and training settings are those of the released unit model (TAG, whose autoencoder
was trained on the 2026_W41 unit data of the insertions that pass the QC filter, with the TAG
split; prepared data in prepared_data_<TAG>). Run in order: evaluate_release.py, train_sweep.py,
evaluate_runs.py, make_figure.py. Reconstruction quality is measured in the
input space the autoencoder trains on: the prepared arrays as stored (max-abs normalized
waveforms, 3D ACGs, population coupling), without any further scaling.
"""

from __future__ import annotations

import json

import numpy as np
import torch

from ephys_atlas.paths import DATA_DIR, RESULTS_DIR
from ephysatlas.unit_level_encoder.config import Config
from ephysatlas.unit_level_encoder.data import load_prepared_data

# ---- settings -----------------------------------------------------------------------------------
TAG = "0.0.1"  # Hub tag (version) of the unit-level model
RELEASE_DIR = RESULTS_DIR / "releases" / "ea-encoder-unit" / f"{TAG}_unit"
PREPARED_DATA_DIR = DATA_DIR / "unit_level_model_data" / f"prepared_data_{TAG}"
OUT_DIR = RESULTS_DIR / "unit_models" / f"ae_dim_sweep_{TAG}"
RUNS_DIR = OUT_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
# -------------------------------------------------------------------------------------------------

MODALITIES = ("waveform", "acg", "stpc")
LABELS = {"waveform": "Waveform", "acg": "3D ACG", "stpc": "Population coupling"}
SPLITS = {"train": 0, "validation": 1, "test": 2}
# A unit is "within the training range" when its peak |coupling| is at most this percentile of
# the TRAIN units' peak |coupling|. The rule depends on the data only, not on any model; it
# removes ~0.1% of TEST units, one of which (peak 114, TRAIN max 90) otherwise carries most of
# the pooled coupling error.
TYPICAL_COUPLING_PERCENTILE = 99.9


def release_config(device: str | None = None) -> Config:
    """The released unit model's configuration, reading the local prepared data."""
    cfg = Config.from_json(RELEASE_DIR / "config.json", device=device)
    cfg.prepared_data_dir = PREPARED_DATA_DIR
    cfg.feature_fidelity = False
    cfg.use_acg = True
    cfg.use_stpc = True
    return cfg


def load_data(cfg: Config):
    """The prepared units with the released probe split (``split.json`` of the release)."""
    split = json.loads((RELEASE_DIR / "split.json").read_text(encoding="utf-8"))
    return load_prepared_data(PREPARED_DATA_DIR, cfg, split_manifest=split)


def modality_array(data, name: str) -> np.ndarray:
    return {"waveform": data.waveforms, "acg": data.acgs, "stpc": data.stpc}[name]


def train_means(data) -> dict[str, np.ndarray]:
    """Per-element mean of each modality over the TRAIN units (the FVE reference)."""
    train = np.flatnonzero(data.split == SPLITS["train"])
    return {
        m: modality_array(data, m)[train].mean(axis=0, dtype=np.float64)
        for m in MODALITIES
    }


def typical_units(data) -> np.ndarray:
    """[N] bool: peak |coupling| within the TRAIN units' TYPICAL_COUPLING_PERCENTILE."""
    peak = np.abs(data.stpc).max(axis=1)
    limit = np.percentile(peak[data.split == SPLITS["train"]], TYPICAL_COUPLING_PERCENTILE)
    return peak <= limit


def summarize(err, dev_mean, dev_own, typical=None) -> dict:
    """Pooled and per-unit reconstruction quality of one modality.

    Args:
        err: [N] per-unit sum of squared reconstruction errors.
        dev_mean: [N] per-unit sum of squared deviations from the TRAIN mean.
        dev_own: [N] per-unit sum of squared deviations from the unit's own mean.
        typical: [N] bool, units within the training coupling range (see ``typical_units``).
    """
    err, dev_mean, dev_own = (np.asarray(a, np.float64) for a in (err, dev_mean, dev_own))
    typical = np.ones(len(err), bool) if typical is None else np.asarray(typical, bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        r2_own = np.where(dev_own > 0, 1.0 - err / dev_own, np.nan)
        r2_mean = np.where(dev_mean > 0, 1.0 - err / dev_mean, np.nan)
    q = np.nanpercentile(r2_own, [25, 50, 75])
    return {
        "fve": float(1.0 - err.sum() / dev_mean.sum()),
        "fve_typical": float(1.0 - err[typical].sum() / dev_mean[typical].sum()),
        "n_atypical_units": int((~typical).sum()),
        "sse": float(err.sum()),
        "sst": float(dev_mean.sum()),
        "median_unit_r2": float(q[1]),
        "q25_unit_r2": float(q[0]),
        "q75_unit_r2": float(q[2]),
        "frac_units_r2_gt_0.9": float(np.nanmean(r2_own > 0.9)),
        "median_unit_fve_vs_train_mean": float(np.nanmedian(r2_mean)),
        "n_units": int(len(err)),
    }


@torch.no_grad()
def reconstruction_metrics(
    model, data, indices, means, device, batch_size: int = 2048, return_units=False
):
    """Fraction of variance explained and per-unit R^2 of each modality on ``indices``.

    FVE = 1 - sum squared error / sum squared deviation from the TRAIN mean, pooled over units and
    elements. Per-unit R^2 = 1 - squared error / squared deviation from the unit's own mean
    (over the elements of that unit's waveform, ACG or coupling curve).
    """
    model.eval()
    mu = {
        m: torch.as_tensor(means[m], dtype=torch.float64, device=device).flatten()
        for m in MODALITIES
    }
    parts = {m: {"err": [], "dev_mean": [], "dev_own": []} for m in MODALITIES}
    indices = np.sort(np.asarray(indices))
    for start in range(0, len(indices), batch_size):
        ids = indices[start : start + batch_size]
        x = {
            m: torch.from_numpy(modality_array(data, m)[ids]).to(device)
            for m in MODALITIES
        }
        rec = model.decode(model.encode(x["waveform"], x["acg"], x["stpc"]))
        for m in MODALITIES:
            xm = x[m].double().flatten(1)
            rm = rec[m].double().flatten(1)
            parts[m]["err"].append((xm - rm).square().sum(1).cpu().numpy())
            parts[m]["dev_mean"].append((xm - mu[m]).square().sum(1).cpu().numpy())
            parts[m]["dev_own"].append(
                (xm - xm.mean(1, keepdim=True)).square().sum(1).cpu().numpy()
            )
    units = {
        m: {k: np.concatenate(v) for k, v in parts[m].items()} for m in MODALITIES
    }
    typical = typical_units(data)[indices]
    for m in MODALITIES:
        n_el = int(np.prod(modality_array(data, m).shape[1:]))
        units[m]["mse"] = units[m]["err"] / n_el
    out = {
        m: summarize(u["err"], u["dev_mean"], u["dev_own"], typical)
        for m, u in units.items()
    }
    for m in MODALITIES:
        out[m]["mse"] = float(units[m]["mse"].mean())
        out[m]["mse_typical"] = float(units[m]["mse"][typical].mean())
    if return_units:
        return out, units
    return out


def best_epoch(history, min_delta: float) -> int:
    """The epoch whose weights ``train_autoencoder`` kept (same rule as its early stopping)."""
    best, kept = np.inf, 0
    for row in history:
        if row["validation"]["total"] < best - min_delta:
            best, kept = row["validation"]["total"], row["epoch"]
    return kept
