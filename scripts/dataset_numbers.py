"""The dataset counts quoted in the paper, for one feature release.

Prints the values of the LaTeX macros of the main text (insertions, sessions, laboratories, regions,
channels, units) and the split sizes, for the insertions the models use: the insertions of the
release minus those the automatic QC marks bad (``ephysatlas.fixtures.pid_qc_filter``: on any
component for the channel counts; the units come from the unit-level release's prepared data, which
leave out the insertions bad for their alignment, AP band or waveforms). Sessions and laboratories are read from Alyx
(REST, one query per insertion, cached under DATA_DIR/alignment/). The unit counts need the prepared
unit data of the release (``scripts/run_unit_model.py`` prepares it).

Settings at the top; about a minute on the first run (Alyx queries), seconds afterwards.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR

# --- user-editable settings ---------------------------------------------------------------------
VINTAGE = "2026_W50"  # feature and cells-aggregates release: channels and units
PROJECT = "ea_active"
UNIT_PROJECT = "ibl_neuropixel_brainwide_01"  # cells aggregates (units, insertion details)
# Release whose probe splits the counts use. The 1.0.0 models keep the 0.0.1 splits: W50 has the same
# insertions and QC as W42, and the insertions W50 drops had units only (training).
SPLIT_TAG = "0.0.1"
CHANNEL_RELEASE = RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{SPLIT_TAG}_encoder"  # local, else the Hub
UNIT_SPLIT = RESULTS_DIR / "releases" / "splits" / f"split_{SPLIT_TAG}_unit.json"  # local, else the Hub
# Prepared unit data of the unit-level release, as run_unit_model.py writes it (prepared_data_<model version>),
# from VINTAGE's cells aggregates
UNIT_PREPARED = DATA_DIR / "unit_level_model_data" / "prepared_data_1.0.0"
REGION_MAPPING = "Allen"  # parcellation of the region count (iblatlas mapping: "Allen", "Beryl", "Cosmos")
MIN_CHANNELS_PER_REGION = 1  # a region counts as covered with at least this many channels (the paper: 1)
ALYX = "https://alyx.internationalbrainlab.org"
# -------------------------------------------------------------------------------------------------


def split_file(local: Path, repo_id: str) -> Path:
    """The split.json of a release: the local file if present, else the one published on the Hub."""
    if local.exists():
        return local
    from ephysatlas import model_registry

    return model_registry.resolve_model(repo_id, revision=SPLIT_TAG).joinpath("split.json")


def sessions_and_labs(pids: list[str]) -> pd.DataFrame:
    """pid -> session (eid) and laboratory, from Alyx; cached between runs."""
    cache = DATA_DIR / "alignment" / "insertion_sessions.pqt"
    known = pd.read_parquet(cache) if cache.exists() else pd.DataFrame(columns=["pid", "eid", "lab"])
    missing = sorted(set(pids) - set(known["pid"]))
    if missing:
        from concurrent.futures import ThreadPoolExecutor

        from one.api import ONE

        one = ONE(base_url=ALYX)

        def query(pid):
            ins = one.alyx.rest("insertions", "list", id=pid, no_cache=True)[0]
            return {"pid": pid, "eid": str(ins["session"]), "lab": ins["session_info"]["lab"]}

        with ThreadPoolExecutor(max_workers=4) as pool:
            rows = list(pool.map(query, missing))
        known = pd.concat([known, pd.DataFrame(rows)], ignore_index=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        known.to_parquet(cache)
    return known.set_index("pid").loc[pids]


def sampled_voxels(xyz_m: np.ndarray) -> dict:
    """Voxels of the release's 200 um context grid inside the brain, and those holding a channel
    (channels at their own position, not mirrored; both hemispheres)."""
    from ephysatlas.spatial_encoder.utils import AtlasPCAConfig, ContextAtlasManager

    ctx = ContextAtlasManager(AtlasPCAConfig(), regenerate_context=False, output_dir=CHANNEL_RELEASE)
    brain = np.any(ctx.cell_pca != 0, axis=0)  # [X, Z, Y]
    xi, yi, zi = ctx.voxel_indices(xyz_m, mirror=False)
    sampled = np.zeros_like(brain)
    sampled[xi, zi, yi] = True
    return {"brain_voxels_200um": int(brain.sum()), "sampled_brain_voxels_200um": int((sampled & brain).sum())}


def main():
    from ephysatlas.fixtures import pid_qc_filter
    from iblatlas.regions import BrainRegions

    channels = pd.read_parquet(DATA_DIR / PROJECT / VINTAGE / "agg_full" / "channels.pqt")
    all_pids = channels.index.get_level_values("pid").unique()
    excluded = set(pid_qc_filter.excluded_pids())
    pids = sorted(set(all_pids) - excluded)
    channels = channels[channels.index.get_level_values("pid").isin(pids)]

    br = BrainRegions()
    regions = br.id2acronym(br.remap(channels["atlas_id"].to_numpy(), source_map="Allen", target_map=REGION_MAPPING))
    per_region = pd.Series(regions).value_counts().drop(["root", "void"], errors="ignore")
    ses = sessions_and_labs(pids)

    out = {
        "release": VINTAGE,
        "splits": SPLIT_TAG,
        "insertions_in_release": int(len(all_pids)),
        "excluded_qc": int(len(excluded & set(all_pids))),
        "qc_level": pid_qc_filter.LEVEL,
        "NInsertionCount": len(pids),
        "NSessionCount": int(ses["eid"].nunique()),
        "NLabCount": int(ses["lab"].nunique()),
        "NChannelCount": int(len(channels)),
        "NRegionCount": int((per_region >= MIN_CHANNELS_PER_REGION).sum()),
        "region_count_definition": f"{REGION_MAPPING} regions with >= {MIN_CHANNELS_PER_REGION} channels",
    }

    # Insertion details of the cells aggregates: histology status, Brain-Wide Map membership, mouse.
    details = pd.read_parquet(DATA_DIR / UNIT_PROJECT / "cells_aggregates" / VINTAGE / "df_probe_details.pqt")
    details = details.set_index("pid")
    out["histology_only"] = int((details.reindex(all_pids)["histology"] == "traced").sum())
    out["bwm_insertions"] = int(details.reindex(all_pids)["bwm"].fillna(False).astype(bool).sum())
    out["NMouseCount"] = int(details.reindex(pids)["subject"].nunique())

    if (CHANNEL_RELEASE / "merfish_vol_pca.npy").exists():
        out.update(sampled_voxels(channels[["x", "y", "z"]].to_numpy()))

    channel_split = split_file(CHANNEL_RELEASE / "split.json", "int-brain-lab/ea-encoder-channel")
    if channel_split.exists():
        split = json.loads(channel_split.read_text())
        test = set(split["test_pids"])
        train_eids = set(ses.loc[[p for p in split["train_pids"] if p in ses.index], "eid"])
        out["split"] = {k: len(split[k]) for k in ("train_pids", "validation_pids", "test_pids")}
        out["test_channels"] = int(channels.index.get_level_values("pid").isin(test).sum())
        out["test_mice"] = int(details.reindex(sorted(test))["subject"].nunique())
        out["test_insertions_sharing_a_session_with_training"] = int(
            sum(ses.loc[p, "eid"] in train_eids for p in test if p in ses.index)
        )

    prepared = Path(UNIT_PREPARED)
    if (prepared / "pids.npy").exists():
        unit_pids = np.load(prepared / "pids.npy", allow_pickle=True).astype(str)
        out["NUnitCount"] = int(len(unit_pids))
        out["unit_insertions"] = int(len(np.unique(unit_pids)))
        unit_split = split_file(UNIT_SPLIT, "int-brain-lab/ea-encoder-unit")
        if unit_split.exists():
            usplit = json.loads(unit_split.read_text())
            for name, key in (("validation", "validation_pids"), ("test", "test_pids")):
                sel = np.isin(unit_pids, usplit[key])
                out[f"units_{name}"] = [int(sel.sum()), int(len(np.unique(unit_pids[sel])))]
            # Unit-only insertions absent from the split go to training (unit_level_encoder.data.build_split).
            sel = ~np.isin(unit_pids, usplit["validation_pids"] + usplit["test_pids"])
            out["units_train"] = [int(sel.sum()), int(len(np.unique(unit_pids[sel])))]
    print(json.dumps(out, indent=1))
    path = RESULTS_DIR / "paper_numbers" / f"dataset_numbers_{VINTAGE}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
