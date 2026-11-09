"""The automatic data split of a release: every insertion of the feature release, grouped by session.

The sessions (two-probe sessions stay together) are shuffled with a fixed seed and assigned to the
test set (FRACTIONS["test"] of the insertions), the validation set and the training set, by
insertion count. No label is used to make the split. The insertions the automatic QC marks bad
(``ephysatlas.fixtures.pid_qc_filter``: on any component for the channel-level model; for their
alignment, AP band or waveforms for the unit-level model) are then left out of each set; the
test insertions left out are kept in the file (``test_qc_bad_pids``) for the post-hoc analyses.

Writes ``RESULTS_DIR/releases/splits/split_<RELEASE_TAG>.json`` (channel-level model) and
``split_<RELEASE_TAG>_unit.json`` (unit-level model), both read by the training scripts, and
``split_<RELEASE_TAG>_all.json``, the split of every insertion before the QC (the QC figures).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ephys_atlas.paths import RESULTS_DIR

# %% User settings --------------------------------------------------------------------------------
VINTAGE = "2026_W42"  # feature release
RELEASE_TAG = "0.0.1"  # models trained on this split
SEED = 2026
FRACTIONS = {"test": 0.20, "validation": 0.10}  # the rest is training
OUT_DIR = RESULTS_DIR / "releases" / "splits"
UNIT_COMPONENTS = ("alignment", "ap", "waveform")  # QC components that exclude an insertion's units


def insertion_sessions(pids: list, cache: Path, chunk: int = 50) -> dict:
    """``{pid: eid}``, the session of each insertion, from Alyx, cached in the CSV ``cache``."""
    known = {}
    if cache.exists():
        table = pd.read_csv(cache, dtype=str)
        known = dict(zip(table["pid"], table["eid"]))
    todo = [p for p in pids if p not in known]
    if todo:
        from one.api import ONE

        one = ONE(base_url="https://alyx.internationalbrainlab.org", silent=True)
        for k in range(0, len(todo), chunk):
            part = todo[k : k + chunk]
            for rec in one.alyx.rest("insertions", "list", django=f"id__in,{part}", no_cache=True):
                known[str(rec["id"])] = str(rec["session"])
        pd.DataFrame(sorted(known.items()), columns=["pid", "eid"]).to_csv(cache, index=False)
    return {p: known[p] for p in pids if p in known}


def session_split(pids: list, eid_of: dict, seed: int = SEED) -> dict:
    """``{train_pids, validation_pids, test_pids}``: sessions shuffled with ``seed``, then filled
    into test and validation up to their fractions of the insertions, the rest into training."""
    rng = np.random.default_rng(seed)
    sessions = pd.Series(pids).groupby(pd.Series([eid_of[p] for p in pids])).apply(list)
    targets = {k: round(f * len(pids)) for k, f in FRACTIONS.items()}
    sets = {"test_pids": [], "validation_pids": [], "train_pids": []}
    for i in rng.permutation(len(sessions)):
        members = sessions.iloc[i]
        if len(sets["test_pids"]) + len(members) <= targets["test"]:
            sets["test_pids"] += members
        elif len(sets["validation_pids"]) + len(members) <= targets["validation"]:
            sets["validation_pids"] += members
        else:
            sets["train_pids"] += members
    return {k: sorted(v) for k, v in sets.items()}


def filtered(split: dict, bad: set, note: str) -> dict:
    out = {k: [p for p in v if p not in bad] for k, v in split.items()}
    out["test_qc_bad_pids"] = sorted(p for p in split["test_pids"] if p in bad)
    out["excluded_pids"] = sorted(bad)
    out["seed"] = SEED
    out["source"] = (
        f"automatic split of the {sum(len(v) for v in split.values())} insertions of {VINTAGE}, grouped by "
        f"session (seed {SEED}); {note}"
    )
    return out


def main():
    from ephysatlas.alignment.data import ChannelDataset
    from ephysatlas.fixtures import pid_qc_filter

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pids = sorted(map(str, ChannelDataset.load(VINTAGE, exclude_pids=[]).pids))
    eid_of = insertion_sessions(pids, cache=OUT_DIR / f"sessions_{VINTAGE}.csv")
    split = session_split(pids, eid_of)
    qc = f"QC filter {pid_qc_filter.VINTAGE} level {pid_qc_filter.LEVEL}"
    outputs = {
        f"split_{RELEASE_TAG}_all.json": filtered(split, set(), "before the QC"),
        f"split_{RELEASE_TAG}.json": filtered(
            split, set(pid_qc_filter.excluded_pids()), f"insertions bad on any component at {qc} left out"),
        f"split_{RELEASE_TAG}_unit.json": filtered(
            split, set(pid_qc_filter.excluded_pids(UNIT_COMPONENTS)),
            f"insertions bad for their {', '.join(UNIT_COMPONENTS)} at {qc} left out"),
    }
    for name, payload in outputs.items():
        (OUT_DIR / name).write_text(json.dumps(payload, indent=1))
        print(name, {k: len(v) for k, v in payload.items() if isinstance(v, list)})


if __name__ == "__main__":
    main()
