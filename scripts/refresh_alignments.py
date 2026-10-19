"""Derive a feature release whose channel and unit positions follow the current Alyx alignments.

Some insertions were re-aligned after the feature release was aggregated (re-uploaded alignments).
For the insertions given (PIDS_FILE, or the "Validated - New upload" rows of the alignment revision
sheet), this script reads the channel locations of the "Ephys aligned histology track" from Alyx
(REST, no downloads), interpolates the few channels Alyx does not list (reference channels) along
the probe axis, re-labels them in the Allen atlas, and writes:

- DATA_DIR/ea_active/<NEW_LABEL>/agg_full/: the channel feature tables of SOURCE_LABEL with the new
  positions (x, y, z, atlas_id, acronym) for those insertions; other tables are hard-linked;
- DATA_DIR/<UNIT_PROJECT>_<NEW_LABEL>/cells_aggregates/: the unit tables with the units' positions
  re-derived from their peak channel; the large unit arrays are hard-linked;
- a manifest (refresh_manifest.json) with the insertions, their displacement and the Alyx source.

When NEW_LABEL is also the label of the S3 release it derives from (e.g. 2026_W42), download that
release to a staging folder first (SOURCE_DATA_DIR) so that the source and the derived tables
are different files.

Settings at the top; run once before training a release on NEW_LABEL.
"""
import json
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pandas as pd
from ephys_atlas.paths import DATA_DIR

# --- user-editable settings ---------------------------------------------------------------------
SOURCE_LABEL = "2026_W42"
NEW_LABEL = "2026_W42"
SOURCE_DATA_DIR = DATA_DIR / "_s3_staging"  # where SOURCE_LABEL's tables are (DATA_DIR, or a staging copy of the S3 release)
PROJECT = "ea_active"
UNIT_PROJECT = "ibl_neuropixel_brainwide_01"
REVISION_SHEET = Path.home() / "Downloads" / "Alignment and data revision.xlsx"
PIDS_FILE = DATA_DIR / "alignment" / "pids_new_upload_2026_W41.txt"  # one pid per line; None: "Validated - New upload" rows of REVISION_SHEET
ALYX = "https://alyx.internationalbrainlab.org"
MIN_SHIFT_UM = 2.0  # insertions whose median channel shift is below this keep their stored positions (rounding)
# -------------------------------------------------------------------------------------------------


def new_upload_pids():
    if PIDS_FILE:
        return [p.strip() for p in Path(PIDS_FILE).read_text().split() if p.strip()]
    sheet = pd.read_excel(REVISION_SHEET, "Sheet1")
    return sorted(set(sheet.loc[sheet["status.1"] == "Validated - New upload", "pid"].astype(str).str.strip()))


def alyx_channels(one, pid, axial_um, lateral_um):
    """[n, 3] positions (m) of the channels at (axial_um, lateral_um) from the ephys-aligned track."""
    traj = {t["id"]: t for t in one.alyx.rest("trajectories", "list", probe_insertion=pid)}
    aligned = [t for t in traj.values() if t["provenance"] == "Ephys aligned histology track"]
    if not aligned:
        raise RuntimeError(f"{pid}: no ephys-aligned trajectory in Alyx")
    a = pd.DataFrame(one.alyx.rest("channels", "list", probe_insertion=pid))
    a = a[a.trajectory_estimate == aligned[0]["id"]]
    key = pd.Series(np.arange(len(a)), index=pd.MultiIndex.from_arrays([a.axial.to_numpy(), a.lateral.to_numpy()]))
    xyz = np.full((len(axial_um), 3), np.nan)
    for i, (ax, la) in enumerate(zip(axial_um, lateral_um)):
        j = key.get((ax, la))
        if j is not None:
            xyz[i] = a.iloc[int(j)][["x", "y", "z"]].to_numpy(float) / 1e6
    miss = ~np.isfinite(xyz).all(1)
    if miss.any():  # reference channels: interpolate each coordinate along the probe axis
        for d in range(3):
            xyz[miss, d] = np.interp(axial_um[miss], axial_um[~miss], xyz[~miss, d])
    return xyz, int(miss.sum()), aligned[0]


def link_or_copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main():
    from iblatlas.atlas import AllenAtlas
    from one.api import ONE

    one = ONE(base_url=ALYX, silent=True, mode="remote")
    ba = AllenAtlas(25)
    pids = new_upload_pids()
    src = SOURCE_DATA_DIR / PROJECT / SOURCE_LABEL / "agg_full"
    dst = DATA_DIR / PROJECT / NEW_LABEL / "agg_full"
    if src.resolve() == dst.resolve():
        raise ValueError(f"the source and derived tables are the same folder ({src}): set SOURCE_DATA_DIR")
    channels = pd.read_parquet(src / "channels.pqt")
    report, new_pos = [], {}
    for pid in pids:
        if pid not in channels.index.get_level_values("pid"):
            report.append({"pid": pid, "status": "not in feature release"}); continue
        ch = channels.loc[pid]
        xyz, n_interp, traj = alyx_channels(one, pid, ch.axial_um.to_numpy(float), ch.lateral_um.to_numpy(float))
        old = ch[["x", "y", "z"]].to_numpy(float)
        ids = ba.get_labels(xyz)
        shift = float(np.median(np.linalg.norm(xyz - old, axis=1)) * 1e6)
        if shift >= MIN_SHIFT_UM:
            new_pos[pid] = (xyz, ids)
        report.append({"pid": pid, "status": "updated" if shift >= MIN_SHIFT_UM else "unchanged (already current)", "trajectory_id": traj["id"], "trajectory_datetime": traj.get("datetime"),
                       "median_shift_um": float(np.median(np.linalg.norm(xyz - old, axis=1)) * 1e6),
                       "max_shift_um": float(np.max(np.linalg.norm(xyz - old, axis=1)) * 1e6),
                       "frac_channels_region_changed": float(np.mean(ids != ch.atlas_id.to_numpy())), "n_interpolated": n_interp})
        print(f"{pid}: median shift {report[-1]['median_shift_um']:.0f} um, region changed on {100 * report[-1]['frac_channels_region_changed']:.0f}% of channels")

    def patch(df):
        df = df.copy()
        acr = dict(zip(ba.regions.id, ba.regions.acronym))
        for pid, (xyz, ids) in new_pos.items():
            rows = df.index.get_level_values("pid") == pid
            if not rows.any():
                continue
            chan = df.index.get_level_values("channel")[rows].to_numpy()
            order = channels.loc[pid].index.to_numpy()
            pos = pd.Series(np.arange(len(order)), index=order)[chan].to_numpy()
            for d, c in enumerate("xyz"):
                if c in df.columns:
                    df.loc[rows, c] = xyz[pos, d]
            if "atlas_id" in df.columns:
                df.loc[rows, "atlas_id"] = ids[pos]
            if "acronym" in df.columns:
                df.loc[rows, "acronym"] = [acr[i] for i in ids[pos]]
        return df

    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.glob("*.pqt")):
        cols = pq.read_schema(f).names
        if {"x", "y", "z"} <= set(cols):
            patch(pd.read_parquet(f)).to_parquet(dst / f.name)
            print("patched", f.name)
        else:
            link_or_copy(f, dst / f.name)

    # units: positions of the units of the refreshed insertions from their peak channel
    usrc = DATA_DIR / UNIT_PROJECT / "cells_aggregates"
    udst = DATA_DIR / f"{UNIT_PROJECT}_{NEW_LABEL}" / "cells_aggregates"
    for f in sorted(usrc.iterdir()):
        if f.name in ("clusters.table.pqt", "clusters_good.table.pqt"):
            t = pd.read_parquet(f)
            acr = dict(zip(ba.regions.id, ba.regions.acronym))
            for pid, (xyz, ids) in new_pos.items():
                rows = (t["pid"].astype(str) == pid).to_numpy()
                if not rows.any():
                    continue
                order = channels.loc[pid].index.to_numpy()
                pos = pd.Series(np.arange(len(order)), index=order)[t.loc[rows, "channels"].astype(int).to_numpy()].to_numpy()
                t.loc[rows, ["x", "y", "z"]] = xyz[pos]
                t.loc[rows, "atlas_id"] = ids[pos]
                if "acronym" in t.columns:
                    t.loc[rows, "acronym"] = [acr[i] for i in ids[pos]]
            udst.mkdir(parents=True, exist_ok=True)
            t.to_parquet(udst / f.name)
            print("patched", f.name)
        elif f.is_file():
            link_or_copy(f, udst / f.name)
    manifest = {"source_label": SOURCE_LABEL, "source_dir": str(src), "new_label": NEW_LABEL, "created": datetime.now().isoformat(timespec="seconds"),
                "alyx": ALYX, "trajectory_provenance": "Ephys aligned histology track", "insertions": report}
    for d in (dst, udst):
        (d / "refresh_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"wrote {dst} and {udst}; {sum(r['status'] == 'updated' for r in report)} insertions updated")


if __name__ == "__main__":
    main()
