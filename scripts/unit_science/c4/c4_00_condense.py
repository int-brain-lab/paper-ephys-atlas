"""Condense a C4 database file (Beau et al. 2025) to what the unit-level analyses need.

Kept, per unit (lossless unless noted): spike sample indices (delta-encoded uint32), sane_spikes and
fn_fp_filtered_spikes masks, amplitudes (float32), sane_periods, mean_waveform_preprocessed
(float32), channel_ids, channelmap, channel_noise_std (float32), and every scalar field (labels,
dataset id, line, layer, SNRs, sampling rate, scaling factor, ...) in a unit table.
Dropped: raw_waveforms (1,000 individual spikes per unit) and raw_voltage_snippet (30 s of raw
voltage), which are ~93% of the original files and are not used by the unit model.
Ragged per-unit arrays are concatenated with an offsets array; all datasets are gzip + shuffle.

The C4 databases are read from, and the condensed files written to, DATA_DIR/c4.

Usage:  python c4_00_condense.py C4_database_hull_labelled.h5 [more files ...]
Reading: see load_unit() below.
"""
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from ephys_atlas.paths import DATA_DIR

C4_DATA = DATA_DIR / "c4"
RAGGED = {"spike_indices": np.uint32, "sane_spikes": bool, "fn_fp_filtered_spikes": bool, "amplitudes": np.float32}
FIXED = {"mean_waveform_preprocessed": np.float32, "channel_ids": np.uint16, "channelmap": np.int16, "channel_noise_std": np.float32}
DROPPED = ("raw_waveforms", "raw_voltage_snippet")
GZ = dict(compression="gzip", compression_opts=6, shuffle=True)


def _scalar(ds):
    v = ds[()]
    return v.decode() if isinstance(v, bytes) else (v.item() if isinstance(v, np.generic) else v)


def condense(src: Path, dst: Path):
    t0 = time.time()
    with h5py.File(src, "r") as f:
        keys = sorted((k for k in f if "neuron" in k), key=lambda k: int(k.rsplit("_", 1)[-1]))
        rows, ragged, fixed, periods = [], {k: [] for k in RAGGED}, {k: [] for k in FIXED}, []
        for i, k in enumerate(keys):
            g = f[k]
            row = {"key": k}
            for name, ds in g.items():
                if name in RAGGED or name in FIXED or name in DROPPED or name == "sane_periods":
                    continue
                if ds.shape == ():
                    row[name] = _scalar(ds)
            for name, dt in RAGGED.items():
                ragged[name].append(np.asarray(g[name][:], dt))
            for name, dt in FIXED.items():
                fixed[name].append(np.asarray(g[name][:], dt))
            ds = g.get("sane_periods")
            sp = np.asarray(ds[()], np.float64).reshape(-1, 2) if ds is not None and ds.shape not in ((),) and ds.size % 2 == 0 else np.zeros((0, 2))
            row["sane_periods_missing"] = ds is None or ds.shape == ()
            periods.append(sp)
            row["n_spikes"] = len(ragged["spike_indices"][-1])
            rows.append(row)
            if i % 200 == 0:
                print(f"  {i}/{len(keys)} read, {time.time() - t0:.0f} s", flush=True)
    table = pd.DataFrame(rows)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(dst, "w") as h:
        h.attrs["source"] = src.name
        h.attrs["dropped"] = ",".join(DROPPED)
        h.attrs["note"] = "spike_indices are delta-encoded per unit (first value absolute); see load_unit()"
        offsets = np.r_[0, np.cumsum([len(a) for a in ragged["spike_indices"]])].astype(np.int64)
        h.create_dataset("spike_offsets", data=offsets)
        deltas = [np.diff(a, prepend=np.uint32(0)).astype(np.uint32) if len(a) else a for a in ragged["spike_indices"]]
        h.create_dataset("spike_indices_delta", data=np.concatenate(deltas), **GZ)
        for name in ("sane_spikes", "fn_fp_filtered_spikes"):
            h.create_dataset(name, data=np.concatenate(ragged[name]), **GZ)
        h.create_dataset("amplitudes", data=np.concatenate(ragged["amplitudes"]), **GZ)
        for name, arrs in fixed.items():
            if len({a.shape for a in arrs}) == 1:
                h.create_dataset(name, data=np.stack(arrs), **GZ)
            else:  # ragged channel counts: pad with NaN / max value
                n = max(a.shape[0] for a in arrs)
                pad = np.full((len(arrs), n) + arrs[0].shape[1:], np.nan if np.issubdtype(arrs[0].dtype, np.floating) else np.iinfo(arrs[0].dtype).max, arrs[0].dtype)
                for j, a in enumerate(arrs):
                    pad[j, :len(a)] = a
                h.create_dataset(name, data=pad, **GZ)
        h.create_dataset("n_channels", data=np.array([len(a) for a in fixed["channel_ids"]], np.int16))
        p_off = np.r_[0, np.cumsum([len(p) for p in periods])].astype(np.int64)
        h.create_dataset("sane_periods_offsets", data=p_off)
        h.create_dataset("sane_periods", data=np.concatenate(periods) if len(periods) else np.zeros((0, 2)), **GZ)
    table.to_parquet(dst.with_suffix(".units.pqt"))
    print(f"{src.name}: {len(table)} units -> {dst} ({dst.stat().st_size / 1e6:.1f} MB + table), {time.time() - t0:.0f} s")
    return table


def load_unit(path: Path, i: int) -> dict:
    """Arrays of unit i (row i of the .units.pqt table) from a condensed file."""
    with h5py.File(path, "r") as h:
        a, b = h["spike_offsets"][i], h["spike_offsets"][i + 1]
        p0, p1 = h["sane_periods_offsets"][i], h["sane_periods_offsets"][i + 1]
        out = {"spike_indices": np.cumsum(h["spike_indices_delta"][a:b].astype(np.uint64)).astype(np.uint32),
               "sane_spikes": h["sane_spikes"][a:b], "fn_fp_filtered_spikes": h["fn_fp_filtered_spikes"][a:b],
               "amplitudes": h["amplitudes"][a:b], "sane_periods": h["sane_periods"][p0:p1]}
        nc = int(h["n_channels"][i]) if "n_channels" in h else None
        for name in FIXED:
            out[name] = h[name][i][:nc]
    return out


def verify(src: Path, dst: Path, n_check=20, seed=0):
    table = pd.read_parquet(dst.with_suffix(".units.pqt"))
    rng = np.random.default_rng(seed)
    with h5py.File(src, "r") as f:
        for i in rng.choice(len(table), min(n_check, len(table)), replace=False):
            g, u = f[table.key.iloc[i]], load_unit(dst, int(i))
            assert np.array_equal(g["spike_indices"][:], u["spike_indices"]), i
            assert np.array_equal(g["sane_spikes"][:], u["sane_spikes"]) and np.array_equal(g["fn_fp_filtered_spikes"][:], u["fn_fp_filtered_spikes"])
            assert np.allclose(g["mean_waveform_preprocessed"][:], u["mean_waveform_preprocessed"], rtol=1e-6, atol=1e-4)
            assert np.allclose(g["amplitudes"][:], u["amplitudes"], rtol=1e-6)
            assert np.array_equal(g["channelmap"][:], u["channelmap"])
    print(f"verified {min(n_check, len(table))} random units of {dst.name}: spike indices and masks identical, floats within float32 precision")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        src = C4_DATA / name
        dst = C4_DATA / name.replace(".h5", "_condensed.h5")
        condense(src, dst)
        verify(src, dst)
