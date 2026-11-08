"""Test insertions recorded in the same session as a training insertion (leakage control of the split).

The split is drawn per insertion, so a test insertion can share its session (mouse, day) with a
training insertion. For the released split this prints, for the test insertions with such a sibling:

- how many there are, and how far apart the sibling probes are (median over pairs of the median
  distance between the units of the two probes, in the brain's own coordinates);
- the distance from each test unit to the nearest training unit, in the mirrored coordinates the
  models use, for test insertions with and without a sibling (median over units);
- if the voxel-conditional unit-feature NLL of unit_model_validation.py is available, the released
  model's mean NLL on the test insertions without and with a sibling.

Sessions come from the Alyx cache of dataset_numbers.py. Settings at the top; seconds to run.
"""
import json

import numpy as np
import pandas as pd
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR
from scipy.spatial import cKDTree

# --- user-editable settings ---------------------------------------------------------------------
RELEASE_TAG = "0.0.1"  # model version (Hub tag)
VINTAGE = "2026_W41"  # data release of the unit table
CHANNEL_RELEASE = RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{RELEASE_TAG}_encoder"  # split.json
UNIT_PREPARED = DATA_DIR / "unit_level_model_data" / f"prepared_data_{RELEASE_TAG}"  # pids, cluster ids, mirrored xyz
UNIT_TABLE = DATA_DIR / f"ibl_neuropixel_brainwide_01_{VINTAGE}" / "cells_aggregates" / "clusters.table.pqt"
SESSIONS = DATA_DIR / "alignment" / "insertion_sessions.pqt"  # written by dataset_numbers.py
UNIT_MODEL_VALIDATION = RESULTS_DIR / "figures" / "unit_model_validation.npz"  # optional
# -------------------------------------------------------------------------------------------------


def main():
    split = json.loads((CHANNEL_RELEASE / "split.json").read_text())
    train, test = set(split["train_pids"]), set(split["test_pids"])
    eid = pd.read_parquet(SESSIONS).set_index("pid")["eid"]
    train_eids = {eid[p] for p in train if p in eid.index}
    sibling = {p for p in test if p in eid.index and eid[p] in train_eids}

    pids = np.load(UNIT_PREPARED / "pids.npy", allow_pickle=True).astype(str)
    clusters = np.load(UNIT_PREPARED / "cluster_ids.npy")
    xyz_mirrored = np.load(UNIT_PREPARED / "xyz.npy").astype(np.float64)
    table = pd.read_parquet(UNIT_TABLE, columns=["pid", "cluster_id", "x", "y", "z"])
    raw = (
        pd.DataFrame({"pid": pids, "cluster_id": clusters})
        .merge(table.astype({"pid": str}), on=["pid", "cluster_id"], how="left")[["x", "y", "z"]]
        .to_numpy()
    )

    pair_um = []
    for p in sibling:
        mates = [q for q in train if q in eid.index and eid[q] == eid[p]]
        a = raw[pids == p]
        for q in mates:
            b = raw[pids == q]
            if len(a) and len(b):
                pair_um.append(np.median(np.linalg.norm(a[:, None] - b[None], axis=-1)) * 1e6)

    is_train_unit = ~np.isin(pids, list(set(split["validation_pids"]) | test))  # unit-only insertions train
    tree = cKDTree(xyz_mirrored[is_train_unit])
    test_unit = np.isin(pids, list(test))
    nearest_um = tree.query(xyz_mirrored[test_unit])[0] * 1e6
    with_sibling = np.isin(pids[test_unit], list(sibling))
    out = {
        "test_insertions": len(test),
        "test_insertions_with_a_training_sibling": len(sibling),
        "sibling_pair_median_unit_distance_mm": float(np.median(pair_um) / 1e3) if pair_um else None,
        "nearest_training_unit_um_median": {
            "with_sibling": float(np.median(nearest_um[with_sibling])),
            "without_sibling": float(np.median(nearest_um[~with_sibling])),
        },
    }
    if UNIT_MODEL_VALIDATION.exists():
        z = np.load(UNIT_MODEL_VALIDATION, allow_pickle=True)
        scored = z["scored_pids"].astype(str)
        sib = np.isin(scored, list(sibling))
        per_unit = z["unit_nll"].mean(axis=2)  # [method, unit]: mean over the scored features
        out["unit_nll_by_sibling"] = {
            str(name): {
                "without_sibling": float(per_unit[m, ~sib].mean()),
                "with_sibling": float(per_unit[m, sib].mean()),
            }
            for m, name in enumerate(z["method_names"])
        }
        out["scored_insertions"] = {
            "without_sibling": int(len(np.unique(scored[~sib]))),
            "with_sibling": int(len(np.unique(scored[sib]))),
        }
    print(json.dumps(out, indent=1))
    path = RESULTS_DIR / "paper_numbers" / f"split_session_check_{VINTAGE}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
