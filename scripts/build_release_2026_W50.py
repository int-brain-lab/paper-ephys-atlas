"""Build the 2026_W50 feature and unit release from 2026_W42 (ELECTRA_RELEASE_DECISIONS.md, Part 1).

What changes from 2026_W42:

- the units are restricted to the insertions of the feature release (1,049): the NP2.4 insertions
  that have units but no channel features are dropped, from the tables and from every array whose
  rows follow a table;
- every unit takes the position and region (x, y, z, atlas_id, acronym) of its peak channel in
  channels.pqt, so that units and channels agree by construction;
- optionally, channels that differ from SpikeSortingLoader.load_channels() on internal Alyx are
  patched (``--channel-patch``), in channels.pqt and df_all_cols_merged.pqt, before the units
  take their positions;
- df_probe_details.pqt is restricted to the feature insertions, takes the loader's histology
  source (``--loader-check``) and is versioned in cells_aggregates/2026_W50/.

The output mirrors the S3 layout under DST:

    DST/features/ea_active/2026_W50/agg_full/...
    DST/projects/ibl_neuropixel_brainwide_01/cells_aggregates/2026_W50/...

Arrays are streamed in chunks, so memory stays low; disk needs about the size of the input arrays.
With ``--tables-only`` the arrays are skipped (to check the tables on a machine without them).

Usage:

    python build_release_2026_W50.py --src-features .../ea_active/2026_W42/agg_full \
        --src-cells .../cells_aggregates/2026_W42 --src-probe-details .../df_probe_details.pqt \
        --loader-check loader_check.pqt [--channel-patch patch.pqt] --dst /path/to/out
"""
import argparse
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

LABEL = "2026_W50"
SOURCE_LABEL = "2026_W42"
FEATURE_PROJECT = "ea_active"
UNIT_PROJECT = "ibl_neuropixel_brainwide_01"
POSITION_COLUMNS = ["x", "y", "z", "atlas_id", "acronym"]
CHANNEL_TABLES = ["channels.pqt", "df_all_cols_merged.pqt"]  # tables that carry channel positions
FEATURE_TABLES = CHANNEL_TABLES + ["raw_ephys_features.pqt", "raw_ephys_features_denoised.pqt", "snippets_df.pqt"]
# arrays whose rows follow a table: {array: table}
ROW_ARRAYS = {
    "clusters.acgs_3d.npy": "clusters.table.pqt",
    "clusters.acgs_log.npy": "clusters.table.pqt",
    "clusters.waveforms_peak.npy": "clusters.table.pqt",
    "clusters_good.stlfp.npy": "clusters_good.table.pqt",
    "clusters_good.stpc.npy": "clusters_good.table.pqt",
    "waveforms.voltage.npy": "waveforms.table.pqt",
}
COPY_AS_IS = ["acgs_3d.times.npy", "acgs_log.times.npy"]
CHUNK_ROWS = 200_000
MAX_CHANNEL_SHIFT_UM = 2.0  # loader-check tolerance below which a channel is considered identical


def patch_channels(df, patch):
    """Overwrite channel positions and regions from a patch table.

    Parameters
    ----------
    df : pd.DataFrame
        Channel table indexed by (pid, channel), with axial_um and lateral_um columns.
    patch : pd.DataFrame
        Columns pid, axial_um, lateral_um and POSITION_COLUMNS, from SpikeSortingLoader.

    Returns
    -------
    pd.DataFrame
        The patched table, and the number of channels patched as the attribute ``n_patched``.
    """
    flat = df.reset_index()
    key = ["pid", "axial_um", "lateral_um"]
    merged = flat[key].merge(patch, on=key, how="left")
    rows = merged["x"].notna().to_numpy()
    for c in POSITION_COLUMNS:
        if c in flat.columns:
            flat.loc[rows, c] = merged.loc[rows, c].to_numpy()
    out = flat.set_index(df.index.names)
    out.attrs["n_patched"] = int(rows.sum())
    return out


def unit_positions(units, channels):
    """Copy the position and region of each unit's peak channel onto the unit.

    Parameters
    ----------
    units : pd.DataFrame
        Unit table with columns pid and channels (peak channel index).
    channels : pd.DataFrame
        Channel table indexed by (pid, channel).

    Returns
    -------
    pd.DataFrame
        The unit table with x, y, z, atlas_id, acronym (and axial_um, lateral_um) of its channel.
    """
    ch = channels.reset_index()[["pid", "channel", "axial_um", "lateral_um"] + POSITION_COLUMNS]
    ch = ch.rename(columns={"channel": "channels"})
    key = pd.DataFrame({"pid": units["pid"].astype(str).to_numpy(), "channels": units["channels"].astype(int).to_numpy()})
    m = key.merge(ch.astype({"channels": int}), on=["pid", "channels"], how="left")
    missing = m["x"].isna().to_numpy()
    assert not missing.any(), f"{missing.sum()} units have a peak channel absent from channels.pqt"
    # the probe geometry must already agree: only the brain position is replaced
    for c in ["axial_um", "lateral_um"]:
        assert np.all(units[c].to_numpy() == m[c].to_numpy()), f"unit {c} differs from its channel"
    out = units.copy()
    for c in POSITION_COLUMNS:
        out[c] = m[c].to_numpy().astype(units[c].dtype) if c != "acronym" else m[c].to_numpy()
    return out


def subset_array(src, dst, mask, chunk=CHUNK_ROWS):
    """Write the rows of a .npy array selected by a boolean mask, streaming in chunks.

    Parameters
    ----------
    src, dst : Path
        Input and output .npy files.
    mask : np.ndarray
        Boolean row mask, of the length of the first axis of the input.
    chunk : int
        Rows read at a time.

    Returns
    -------
    tuple
        The shape of the output array.
    """
    a = np.load(src, mmap_mode="r")
    assert a.shape[0] == mask.size, f"{src.name}: {a.shape[0]} rows, table has {mask.size}"
    out = np.lib.format.open_memmap(dst, mode="w+", dtype=a.dtype, shape=(int(mask.sum()),) + a.shape[1:])
    j = 0
    for i in range(0, a.shape[0], chunk):
        block = a[i:i + chunk][mask[i:i + chunk]]
        out[j:j + block.shape[0]] = block
        j += block.shape[0]
    out.flush()
    assert j == out.shape[0]
    return out.shape


def main(args):
    dst_features = args.dst.joinpath("features", FEATURE_PROJECT, LABEL, "agg_full")
    dst_cells = args.dst.joinpath("projects", UNIT_PROJECT, "cells_aggregates", LABEL)
    dst_features.mkdir(parents=True, exist_ok=True)
    dst_cells.mkdir(parents=True, exist_ok=True)
    manifest = {"label": LABEL, "source_label": SOURCE_LABEL, "created": datetime.now(UTC).isoformat(timespec="seconds"),
                    "decisions": "ELECTRA_RELEASE_DECISIONS.md", "files": {}}

    # --- loader check: every insertion's channels against SpikeSortingLoader on internal Alyx -----
    check = pd.read_parquet(args.loader_check).set_index("pid")
    assert (check["error"] == "").all(), f"loader check has errors: {check.index[check['error'] != ''].tolist()}"
    patch = pd.read_parquet(args.channel_patch) if args.channel_patch else None
    differs = check.index[(check["max_um"] > MAX_CHANNEL_SHIFT_UM) | (check["n_label_diff"] > 0)]
    if patch is not None:
        differs = differs.difference(pd.Index(patch["pid"].unique()))
    assert len(differs) == 0, f"{len(differs)} insertions differ from the loader and have no patch: {differs.tolist()}"

    # --- features: copy, patching the channel positions where needed ------------------------------
    channels = pd.read_parquet(args.src_features.joinpath("channels.pqt"))
    feature_pids = set(channels.index.get_level_values("pid"))
    assert set(check.index) == feature_pids, "the loader check must cover exactly the feature insertions"
    for name in FEATURE_TABLES:
        src = args.src_features.joinpath(name)
        if name in CHANNEL_TABLES and patch is not None:
            df = patch_channels(pd.read_parquet(src), patch)
            manifest["files"][name] = {"channels_patched": df.attrs["n_patched"]}
            df.to_parquet(dst_features.joinpath(name))
            if name == "channels.pqt":
                channels = df
        else:
            shutil.copy2(src, dst_features.joinpath(name))
            manifest["files"][name] = {"copied": True}
        pids = set(pd.read_parquet(dst_features.joinpath(name), columns=[]).reset_index()["pid"]) \
            if name != "snippets_df.pqt" else set(pd.read_parquet(dst_features.joinpath(name), columns=["pid"])["pid"])
        assert pids == feature_pids, f"{name}: insertions differ from channels.pqt"
    print(f"features: {len(feature_pids)} insertions, {len(channels)} channels")

    # --- unit tables: restrict to the feature insertions, positions from the peak channel ---------
    masks = {}
    for name in ["clusters.table.pqt", "clusters_good.table.pqt"]:
        units = pd.read_parquet(args.src_cells.joinpath(name))
        keep = units["pid"].astype(str).isin(feature_pids).to_numpy()
        masks[name] = keep
        before = units.loc[keep, ["x", "y", "z"]].to_numpy()
        units = unit_positions(units.loc[keep], channels)
        moved = np.linalg.norm(units[["x", "y", "z"]].to_numpy() - before, axis=1) * 1e6 > MAX_CHANNEL_SHIFT_UM
        units.to_parquet(dst_cells.joinpath(name))
        manifest["files"][name] = {"rows_in": int(keep.size), "rows_out": int(keep.sum()),
                                       "insertions_dropped": sorted(set(pd.read_parquet(args.src_cells.joinpath(name), columns=["pid"])["pid"].astype(str)) - feature_pids),
                                       "units_moved": int(moved.sum()),
                                       "insertions_with_units_moved": int(units.loc[moved, "pid"].nunique())}
        print(f"{name}: {keep.sum()} of {keep.size} units kept, {moved.sum()} moved onto their channel")
    good = pd.read_parquet(dst_cells.joinpath("clusters_good.table.pqt"), columns=["uuids"])
    allu = pd.read_parquet(dst_cells.joinpath("clusters.table.pqt"), columns=["uuids"])
    assert good["uuids"].isin(allu["uuids"]).all(), "good units must be a subset of all units"

    # waveforms.table: one row per (unit, channel) trace, filtered with pyarrow (36 M rows)
    wt = pq.read_table(args.src_cells.joinpath("waveforms.table.pqt"))
    wmask = pc.is_in(pc.cast(wt["pid"], pa.string()), value_set=pa.array(sorted(feature_pids))).to_numpy(zero_copy_only=False)
    masks["waveforms.table.pqt"] = wmask
    pq.write_table(wt.filter(pa.array(wmask)), dst_cells.joinpath("waveforms.table.pqt"))
    manifest["files"]["waveforms.table.pqt"] = {"rows_in": int(wmask.size), "rows_out": int(wmask.sum())}
    del wt

    # --- arrays whose rows follow a table ----------------------------------------------------------
    for name, table in ROW_ARRAYS.items():
        src = args.src_cells.joinpath(name)
        if args.tables_only:
            manifest["files"][name] = {"skipped": "--tables-only"}
            continue
        shape = subset_array(src, dst_cells.joinpath(name), masks[table])
        manifest["files"][name] = {"rows_out": shape[0], "shape": list(shape)}
        print(f"{name}: {shape}")
    for name in COPY_AS_IS:
        if not args.tables_only:
            shutil.copy2(args.src_cells.joinpath(name), dst_cells.joinpath(name))

    # --- df_probe_details: feature insertions only, histology source from the loader --------------
    det = pd.read_parquet(args.src_probe_details)
    det = det[det["pid"].isin(feature_pids)].copy()
    assert det["pid"].is_unique and set(det["pid"]) == feature_pids
    old = det["histology"].copy()
    det["histology"] = det["pid"].map(check["source"]).to_numpy()
    det.to_parquet(dst_cells.joinpath("df_probe_details.pqt"))
    manifest["files"]["df_probe_details.pqt"] = {"rows": len(det), "histology_relabelled": int((old.to_numpy() != det["histology"].to_numpy()).sum()),
                                                     "histology": det["histology"].value_counts().to_dict()}

    # --- final checks -----------------------------------------------------------------------------
    ch = pd.read_parquet(dst_features.joinpath("channels.pqt")).reset_index()
    for name in ["clusters.table.pqt", "clusters_good.table.pqt"]:
        u = pd.read_parquet(dst_cells.joinpath(name), columns=["pid", "channels", "x", "y", "z", "atlas_id"])
        m = u.astype({"pid": str}).merge(ch[["pid", "channel", "x", "y", "z", "atlas_id"]],
                                         left_on=["pid", "channels"], right_on=["pid", "channel"], suffixes=("", "_ch"))
        assert len(m) == len(u)
        d = np.sqrt(sum((m[c] - m[f"{c}_ch"]) ** 2 for c in "xyz")) * 1e6
        assert d.max() == 0 and (m["atlas_id"] == m["atlas_id_ch"]).all(), f"{name}: units not on their channel"
        assert set(u["pid"].astype(str)) <= feature_pids
    manifest["checks"] = "units on their channel (0 um, same atlas_id); unit insertions within the feature insertions; " \
                         "arrays row-aligned with their tables; feature tables share the 1,049 insertions; " \
                         "every channel matches SpikeSortingLoader on internal Alyx"
    dst_cells.joinpath("release_manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    shutil.copy2(dst_cells.joinpath("release_manifest.json"), dst_features.joinpath("release_manifest.json"))
    print(json.dumps({k: v for k, v in manifest["files"].items() if "insertions_dropped" not in v}, indent=1, default=str))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src-features", type=Path, required=True, help="2026_W42 features agg_full folder")
    p.add_argument("--src-cells", type=Path, required=True, help="2026_W42 cells_aggregates folder")
    p.add_argument("--src-probe-details", type=Path, required=True, help="df_probe_details.pqt of 2026_W42")
    p.add_argument("--loader-check", type=Path, required=True,
                   help="per insertion: pid, source, max_um, n_label_diff, error (SpikeSortingLoader vs W42)")
    p.add_argument("--channel-patch", type=Path, default=None,
                   help="pid, axial_um, lateral_um, x, y, z, atlas_id, acronym from SpikeSortingLoader")
    p.add_argument("--dst", type=Path, required=True, help="output root, mirroring the S3 layout")
    p.add_argument("--tables-only", action="store_true", help="skip the large arrays")
    main(p.parse_args())
