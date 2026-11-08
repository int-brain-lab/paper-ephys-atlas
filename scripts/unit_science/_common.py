"""Shared loaders for the putative cell-type analyses of the unit-level model (the putative cell
types figure).

Run the scripts in the order of README.md. Intermediate arrays go to
``RESULTS_DIR/unit_science/data`` and figures to ``RESULTS_DIR/unit_science/figs``; the unit model is
the release of ``scripts/figures/_release.py`` (``UNIT_MODEL`` at ``UNIT_MODEL_REVISION``); the
MERFISH (cellular) and AGEA (molecular) volumes come from the iblatlas cache.
"""
from functools import lru_cache
from pathlib import Path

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
from _release import UNIT_MODEL, UNIT_MODEL_REVISION  # noqa: E402


@lru_cache
def release_dir():
    """The unit-level release: its local directory, or downloaded from the Hub."""
    if Path(UNIT_MODEL).is_dir():
        return Path(UNIT_MODEL)
    from ephysatlas import model_registry
    return Path(model_registry.resolve_model(UNIT_MODEL, revision=UNIT_MODEL_REVISION))


def type_label(k):
    """Display label of putative cell type ``k``."""
    return f"T{int(k)}"


def units():
    return pd.read_parquet(DATA / "units.pqt")


def arrays():
    return {k: np.load(DATA / f"{k}.npy") for k in ("resp", "gamma", "z_scaled", "context_pc")}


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


def gate_nll(gate, loglik):
    from scipy.special import logsumexp
    return -logsumexp(np.log(np.clip(gate, 1e-12, None)) + loglik, axis=1)


@lru_cache
def encoder():
    from ephysatlas.models.unit_encoder import UnitEncoder
    return UnitEncoder(release_dir(), device="cpu")
