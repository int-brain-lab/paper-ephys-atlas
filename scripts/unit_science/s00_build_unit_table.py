"""Build one analysis table of the units of the released unit-level model.

Per unit: split, pid, mirrored xyz, region ids, putative cell type and sub-type (top-down), type
posteriors and log densities, the type weights gamma_k(x) at its position, model-space waveform
features and cluster-table metrics (firing rate, ACG summaries, amplitude, ...).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
import _release  # noqa: E402
from _release import unit_release  # noqa: E402

from _common import DATA as OUT

bundle = unit_release(device="cpu")
data = bundle.data
z = np.asarray(bundle.z_scaled, np.float64)
mixture = bundle.mixture
resp, _ = mixture.posterior(z)
types, subtypes = mixture.assign(z)
loglik = np.concatenate([mixture.type_log_prob(z[i:i + 8192]) for i in range(0, len(z), 8192)])
n = len(z)
gamma = np.concatenate([bundle.context_model.type_weights(np.arange(i, min(i + 8192, n))) for i in range(0, n, 8192)])

from ephysatlas.unit_level_encoder.pipeline import model_space_waveform_features  # noqa: E402

feats = model_space_waveform_features(data, bundle.cfg)
names = list(data.waveform_feature_names)

df = pd.DataFrame(feats, columns=[f"ms_{c}" for c in names])
df["split"] = data.split
df["pid"] = data.pids.astype(str)
df[["x", "y", "z"]] = data.xyz_m
df["cosmos_id"] = data.cosmos_ids
df["beryl_id"] = data.beryl_ids
df["allen_id"] = data.allen_ids
df["type"] = types
df["subtype"] = subtypes
tab_feats = np.asarray(data.waveform_features)
for j, c in enumerate(names):
    df[f"tab_{c}"] = tab_feats[:, j]

# Cluster-table metrics of each unit, joined on (pid, cluster_id), from the cells aggregates the unit
# release was prepared from (its project and the label folder of ephysatlas.data).
import ephysatlas.data  # noqa: E402

good = pd.read_parquet(
    Path(_release.data_dir) / f"ibl_neuropixel_brainwide_01_{_release.UNIT_DATA_VINTAGE}" / "cells_aggregates"
    / ephysatlas.data.CELLS_AGGREGATES_LABEL / "clusters_good.table.pqt"
)
good["pid"] = good["pid"].astype(str)
good["cluster_id"] = good["cluster_id"].astype(np.int64)
df["cluster_id"] = np.asarray(data.cluster_ids, dtype=np.int64)
meta_cols = ["uuids", "firing_rate", "burstiness", "memory", "amp_median", "amp_max",
             "coupling_strength", "coupling_delay", "presence_ratio", "spike_count", "acronym", "atlas_id",
             "axial_um", "lateral_um", "peak_to_trough_duration", "half_peak_duration"]
df = df.merge(good[["pid", "cluster_id"] + meta_cols], on=["pid", "cluster_id"], how="left",
              validate="many_to_one", indicator="matched")
df["matched"] = df["matched"].eq("both")
print("matched", int(df["matched"].sum()), "of", n)

df.to_parquet(OUT / "units.pqt")
np.save(OUT / "resp.npy", resp.astype(np.float32))
np.save(OUT / "loglik.npy", loglik.astype(np.float32))
np.save(OUT / "gamma.npy", gamma.astype(np.float32))
np.save(OUT / "z_scaled.npy", z.astype(np.float32))
np.save(OUT / "context_pc.npy", np.asarray(bundle.context_model.context_pc, np.float32))
print(df.groupby("split").size())
print(df.describe().T.iloc[:, :4])
