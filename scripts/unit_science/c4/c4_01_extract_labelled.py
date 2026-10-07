"""C4 ground-truth units -> inputs of the IBL unit-level model (waveforms, spike trains).

Reads the condensed C4 databases (c4_00_condense.py; Beau et al. 2025): every unit of the Hull
labelled file and the ground-truth units of the Hausser file (granule cells excluded, as in C4), and
writes, per ground-truth unit:
- waveform [20, 128]: C4 'mean_waveform_preprocessed' (22 ch x 180 samples at 30 kHz), channels
  reordered to increasing depth like the IBL waveforms (C4 channel ids run top-down), 20 channels
  centred on the peak channel (peak at index 10, zero-padded at the edges), 128 samples with the
  extremum at sample 42 (as in the IBL waveforms), baseline (first 20 samples) removed, max-abs
  normalised;
- channel_xy [20, 2] (um), NaN for padding;
- spike times (s) of all spikes of the unit (the IBL features use every spike of a cluster);
- labels, session, probe position of the peak channel.
Spike trains go to a separate npz consumed by c4_02_acg3d_linear.py (spikeinterface environment).
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

C4_DATA = Path.home() / "ephys-atlas" / "data" / "c4"
H5_FILES = {"hull": C4_DATA / "C4_database_hull_labelled_condensed.h5", "hausser": C4_DATA / "C4_database_hausser_condensed.h5"}
CLASSES = ("PkC_ss", "PkC_cs", "MLI", "GoC", "MFB")
OUT = Path.home() / "ephys-atlas" / "results" / "unit_science" / "c4"
N_CH, N_T, T_EXTREMUM = 20, 128, 42


def s(x):
    x = x[()]
    return x.decode() if isinstance(x, bytes) else x


def to_model_waveform(mw, cmap, cids):
    # IBL channel order: depth (y) increasing, and within a row the larger x first (NP1 numbering)
    cmap = cmap.astype(float)
    order = np.lexsort((-cmap[:, 0], cmap[:, 1]))
    mw, cmap = mw[order], cmap[order]
    mw = mw - np.median(mw[:, :20], axis=1, keepdims=True)
    pk = int(np.abs(mw).max(1).argmax())
    e = int(np.abs(mw[pk]).argmax())
    out = np.zeros((N_CH, N_T), np.float32)
    xy = np.full((N_CH, 2), np.nan, np.float32)
    t0 = e - T_EXTREMUM
    for j in range(N_CH):
        c = pk - N_CH // 2 + j
        if 0 <= c < len(mw):
            seg = np.zeros(N_T, np.float32)
            lo, hi = max(t0, 0), min(t0 + N_T, mw.shape[1])
            seg[lo - t0:hi - t0] = mw[c, lo:hi]
            out[j] = seg
            xy[j] = cmap[c]
    out /= max(np.abs(out).max(), 1e-8)
    return out, xy, cmap[pk]


rows, wfs, xys, trains = [], [], [], {}
for lab, path in H5_FILES.items():
    table = pd.read_parquet(path.with_suffix(".units.pqt"))
    with h5py.File(path, "r") as h:
        offsets, delta = h["spike_offsets"][:], h["spike_indices_delta"]
        for i, r in table.iterrows():
            if r.ground_truth_label not in CLASSES:
                continue
            nc = int(h["n_channels"][i])
            st = np.cumsum(delta[offsets[i]:offsets[i + 1]].astype(np.uint64)).astype(np.float64) / float(r.sampling_rate)
            cmap = h["channelmap"][i][:nc]
            w, xy, pk_xy = to_model_waveform(h["mean_waveform_preprocessed"][i][:nc].astype(np.float64), cmap, h["channel_ids"][i][:nc])
            uid = f"{lab}:{r.key}"
            rows.append({"uid": uid, "lab": lab, "neuron": r.key, "row": int(i), "label": r.ground_truth_label, "source": r.ground_truth_source,
                         "session": r.dataset_id, "cluster": int(r.neuron_relative_id), "line": r.line, "layer": r.phyllum_layer,
                         "probe": "NP2" if set(cmap[:, 0].tolist()) <= {0, 32} else "NP1",
                         "n_spikes": len(st), "duration_s": float(st.max() - st.min()) if len(st) else np.nan,
                         "firing_rate": len(st) / max(float(st.max() - st.min()), 1e-9), "peak_x_um": float(pk_xy[0]), "peak_y_um": float(pk_xy[1])})
            wfs.append(w); xys.append(xy); trains[uid] = st
df = pd.DataFrame(rows)
OUT.mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "c4_units.csv", index=False)
np.savez(OUT / "c4_waveforms.npz", uid=df.uid.to_numpy(), waveforms=np.stack(wfs), channel_xy=np.stack(xys))
np.savez(OUT / "c4_spike_trains.npz", **{u.replace(":", "__"): t for u, t in trains.items()})
print(df.groupby(["lab", "label"]).size().unstack(0)); print(df.groupby(["lab", "probe"]).size())
print("waveforms", np.stack(wfs).shape, "peak index", np.bincount(np.abs(np.stack(wfs)).max(2).argmax(1)))
