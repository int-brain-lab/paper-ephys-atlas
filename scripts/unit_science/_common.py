"""Shared loaders for the putative cell-type analyses of the unit-level model (paper Figure 5).

Run the scripts in the order of README.md. Intermediate arrays go to
``RESULTS_DIR/unit_science/data`` and figures to ``RESULTS_DIR/unit_science/figs``; the unit model is
the released one on the Hugging Face Hub (``int-brain-lab/ea-encoder-unit``, tag ``VINTAGE`` of
``scripts/figures/_release.py``); the MERFISH (cellular) and AGEA (molecular) volumes come from the
iblatlas cache.
"""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ephys_atlas.paths import RESULTS_DIR

ROOT = RESULTS_DIR / "unit_science"
DATA = ROOT / "data"
OUTF = ROOT / "figs"
DATA.mkdir(parents=True, exist_ok=True)
OUTF.mkdir(parents=True, exist_ok=True)
from iblatlas.atlas import AllenAtlas

ATLAS_CACHE = AllenAtlas._get_cache_dir()
MERFISH_DIR = ATLAS_CACHE / "merfish"
AGEA_DIR = ATLAS_CACHE / "agea"
import sys  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from _release import UNIT_MODEL_REPO_ID, VINTAGE  # noqa: E402


@lru_cache
def release_dir():
    from ephysatlas import model_registry
    return Path(model_registry.resolve_model(UNIT_MODEL_REPO_ID, revision=VINTAGE))


def units():
    return pd.read_parquet(DATA / "units.pqt")


def arrays():
    return {k: np.load(DATA / f"{k}.npy") for k in ("resp", "gamma", "z_scaled", "context_pc")}


def gmm():
    return joblib.load(release_dir() / "global_gmm.joblib")


@lru_cache
def agea_atlas():
    from iblatlas.genomics import agea
    return agea.load_atlas()


def voxel_index(xyz):
    """[N, 3] (ml, dv, ap) indices of the 200 um AGEA/MERFISH grid for positions in m."""
    a = agea_atlas()
    i = a.bc.xyz2i(np.asarray(xyz), mode="clip")
    return np.stack([i[:, 0], i[:, 2], i[:, 1]], axis=1)


@lru_cache
def merfish(level):
    """Denoised composition volume (all types kept, sigma 0.5) and the type table."""
    from iblatlas.genomics.merfish import denoise_volume
    cache = DATA / f"merfish_{level}_denoised.npy"
    a = agea_atlas()
    if cache.exists():
        vol = np.load(cache, mmap_mode="r")
    else:
        raw = np.load(MERFISH_DIR / f"merfish_{level}.npy", mmap_mode="r")
        vol = denoise_volume(raw, a.label != 0, n_drop_non_neuronal=0, sigma=0.5)
        np.save(cache, vol.astype(np.float32))
    labels = np.load(MERFISH_DIR / f"merfish_{level}_labels.npy", allow_pickle=True)
    table = pd.read_parquet(MERFISH_DIR / ("classes.pqt" if level == "class" else "subclasses.pqt"))
    names = table.loc[labels.astype(int)].iloc[:, 0].astype(str).to_numpy()
    tab = table.loc[labels.astype(int)].copy()
    tab["name"] = names
    return vol, tab


def composition_at(xyz, level):
    vol, tab = merfish(level)
    idx = voxel_index(xyz)
    return np.asarray(vol[:, idx[:, 0], idx[:, 1], idx[:, 2]]).T.astype(np.float64), tab


def component_loglik(z):
    g = gmm()
    return g._estimate_weighted_log_prob(np.asarray(z, np.float64)) - np.log(g.weights_)[None, :]


def gate_nll(gate, loglik):
    from scipy.special import logsumexp
    return -logsumexp(np.log(np.clip(gate, 1e-12, None)) + loglik, axis=1)


@lru_cache
def encoder():
    from ephysatlas.models.unit_encoder import UnitEncoder
    enc = UnitEncoder(release_dir(), device="cpu")
    enc._load()
    return enc


def model_weights(xyz, batch=65536):
    """[N, K] mixture weights gamma(x) at positions (m, any hemisphere)."""
    enc = encoder()
    return np.concatenate([w for w, _ in enc._weights_and_context(np.asarray(xyz, np.float32), batch)])


def model_sample_units(xyz, n_samples=16, seed=0, batch=65536):
    """[N, n_samples] dataset indices of the training exemplars the model draws at positions."""
    from ephysatlas.unit_level_encoder.pipeline import readout_settings
    enc = encoder()
    rng = np.random.default_rng(seed)
    rows = np.concatenate([
        enc._knn.sample_context_local(pc, w, n_samples, rng, **readout_settings(enc.cfg))
        for w, pc in enc._weights_and_context(np.asarray(xyz, np.float32), batch)])
    return np.asarray(enc._knn.train_indices)[rows]
