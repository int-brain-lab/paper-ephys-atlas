"""Spike-triggered population coupling (stPC) of the C4 ground-truth units with the IBL estimator.

The IBL stPC (ephysatlas.cells.spike_triggered_population_coupling_windowed) correlates each unit with
the summed activity of ALL sorted units within 500 um on the probe, over the whole recording
(+-500 ms, 1 ms bins), normalised by the neighbours' summed rate and the unit's rate. The population
of a C4 session is every unit of that session in the condensed C4 file of its lab (labelled and
unlabelled). The Hausser file holds the unlabelled units of its ground-truth sessions; the Hull
unlabelled file comes from other recordings, so Hull ground-truth units only have the other
ground-truth units of their session and are reported but flagged. C4 files hold curated units only,
so populations are smaller than in IBL (median 308 neighbours within 500 um for IBL cerebellar units).
Output: c4_stpc.npz (stPC cropped to +-80 ms, 161 samples) and c4_stpc_population.csv.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from ephysatlas.cells import spike_triggered_population_coupling_windowed

C4_DATA = Path.home() / "ephys-atlas" / "data" / "c4"
FILES = {"hull": C4_DATA / "C4_database_hull_labelled_condensed.h5", "hausser": C4_DATA / "C4_database_hausser_condensed.h5"}
OUT = Path.home() / "ephys-atlas" / "results" / "unit_science" / "c4"
RADIUS_UM = 500

units = pd.read_csv(OUT / "c4_units.csv")
out_uid, out_stpc, info = [], [], []
for lab, path in FILES.items():
    table = pd.read_parquet(path.with_suffix(".units.pqt"))
    gt = units[units.lab == lab]
    with h5py.File(path, "r") as h:
        offsets, delta = h["spike_offsets"][:], h["spike_indices_delta"]
        for sess, g_units in gt.groupby("session"):
            rows = np.flatnonzero(table.dataset_id.to_numpy() == sess)
            pos, times = [], []
            for i in rows:
                nc = int(h["n_channels"][i])
                mw = h["mean_waveform_preprocessed"][i][:nc]
                pk = int(np.abs(mw - np.median(mw[:, :20], axis=1, keepdims=True)).max(1).argmax())
                pos.append(h["channelmap"][i][pk])
                times.append(np.cumsum(delta[offsets[i]:offsets[i + 1]].astype(np.uint64)).astype(np.float64) / float(table.sampling_rate.iloc[i]))
            pos = np.array(pos, float)
            gt_rows = set(g_units.row)
            df = pd.DataFrame({"lateral_um": pos[:, 0], "axial_um": pos[:, 1], "bitwise_fail": [0 if i in gt_rows else 1 for i in rows]})
            t = np.concatenate(times); c = np.concatenate([np.full(len(x), j) for j, x in enumerate(times)])
            o = np.argsort(t, kind="stable")
            stpc = spike_triggered_population_coupling_windowed({"times": t[o], "clusters": c[o]}, df.copy())[1]
            i_good = np.flatnonzero(df.bitwise_fail.to_numpy() == 0)
            xy = pos[:, 0] + 1j * pos[:, 1]
            uid_of_row = dict(zip(g_units.row, g_units.uid))
            for j, ig in enumerate(i_good):
                nb = (np.abs(xy - xy[ig]) < RADIUS_UM) & (np.arange(len(df)) != ig)
                out_uid.append(uid_of_row[rows[ig]]); out_stpc.append(stpc[j, 500 - 80:500 + 81])
                info.append({"uid": uid_of_row[rows[ig]], "lab": lab, "session": sess, "n_units_session": len(df),
                             "n_neighbours_500um": int(nb.sum()), "population": "full session" if lab == "hausser" else "ground truth only"})
            print(f"{lab} {sess}: {len(df)} units, {len(i_good)} ground truth, median neighbours {np.median([x['n_neighbours_500um'] for x in info[-len(i_good):]]):.0f}", flush=True)
np.savez(OUT / "c4_stpc.npz", uid=np.array(out_uid), stpc=np.stack(out_stpc).astype(np.float32))
pd.DataFrame(info).to_csv(OUT / "c4_stpc_population.csv", index=False)
print("saved", len(out_uid))
