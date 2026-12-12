"""Held-out R2 of the released channel-level model by tissue, with and without its prediction options.

The released model predicts with the context interpolated between the eight surrounding voxels and
the mean over four neighbour draws; the plain model takes the nearest voxel and the nearest
neighbours. Both are scored like the release (per feature over the channels of the test insertions,
targets clipped to the training percentiles, then the mean over the features), over all channels
and per tissue: grey matter, and fiber tracts, ventricles and Allen root (Cosmos "root").

Writes RESULTS_DIR/paper_numbers/prediction_options_<tag>.csv (the paper's "Neighborhood-Aware
Architecture" methods paragraph).
"""

import json

import numpy as np
import pandas as pd
from ephys_atlas.paths import RESULTS_DIR
from ephysatlas.alignment.data import ChannelDataset
from ephysatlas.alignment.histology import valid_channels
from ephysatlas.alignment.models import ChannelModel
from iblatlas.atlas import AllenAtlas

# %% User settings --------------------------------------------------------------------------------
TAG = "1.0.0"  # channel-level release (model version)
VINTAGE = "2026_W50"  # feature release
RELEASE = RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{TAG}_encoder"
SPLIT = RESULTS_DIR / "releases" / "splits" / "split_0.0.1.json"  # the 1.0.0 models keep the 0.0.1 split
OUT = RESULTS_DIR / "paper_numbers" / f"prediction_options_{TAG}.csv"
FIBER_TRACTS, VENTRICLES, ROOT = 1009, 73, 997  # Allen ids


def r2(y, p):
    """Mean over the features of the per-feature R2 over the channels."""
    ss = np.nansum((y - p) ** 2, axis=0)
    st = np.nansum((y - np.nanmean(y, axis=0)) ** 2, axis=0)
    return float(np.nanmean(1 - ss / np.maximum(st, 1e-12)))


def main():
    ds = ChannelDataset.load(VINTAGE, exclude_pids=[])
    test = json.loads(SPLIT.read_text())["test_pids"]
    index = {str(p): i for i, p in enumerate(ds.pids)}
    released = ChannelModel(str(RELEASE), TAG)
    plain = ChannelModel(str(RELEASE), TAG, trilinear_context=False, neighbour_draws=0)
    stats = released.encoder.preprocessing_stats()
    lo = np.asarray(stats["rec_ephys_low_pctl"], float)
    hi = np.asarray(stats["rec_ephys_high_pctl"], float)
    ba = AllenAtlas()
    Y, A, B, L = [], [], [], []
    for pid in test:
        i = index[str(pid)]
        ok = valid_channels(ds.features[i]) & np.isfinite(ds.human_xyz[i]).all(axis=1)
        xyz = ds.human_xyz[i][ok]
        Y.append(np.clip(ds.features[i][ok].astype(float), lo, hi))
        A.append(released.predict(xyz, pid))
        B.append(plain.predict(xyz, pid))
        L.append(ba.get_labels(xyz, mode="clip"))
    Y, A, B, L = map(np.concatenate, (Y, A, B, L))
    L = np.abs(L)
    fiber = np.isin(L, ba.regions.descendants(ids=[FIBER_TRACTS])["id"])
    ventricles = np.isin(L, ba.regions.descendants(ids=[VENTRICLES])["id"])
    root = L == ROOT
    void = L == 0
    masks = {
        "All": np.ones(len(L), bool),
        "Grey matter": ~(fiber | ventricles | root | void),
        "Root (Cosmos)": fiber | ventricles | root,
        "Fiber tracts": fiber,
        "Allen root": root,
        "Ventricles": ventricles,
    }
    t = pd.DataFrame(
        [
            {"tissue": k, "n": int(m.sum()), "nearest": round(r2(Y[m], B[m]), 3), "release": round(r2(Y[m], A[m]), 3)}
            for k, m in masks.items()
        ]
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT, index=False)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
