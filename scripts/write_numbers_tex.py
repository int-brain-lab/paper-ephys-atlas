"""Write numbers.tex, the counts that main_cell.tex and supplemental_information_cell.tex quote as macros.

Both Overleaf documents load the file with ``\\input{numbers}`` in their preamble, so a count is
defined once and the main text and the supplemental information always agree. The values come
from the outputs of dataset_numbers.py and paper_numbers.py; the few that these scripts do not
compute yet are listed in ``NOT_YET_COMPUTED`` with their source, and the script prints them so
that they are checked before every upload. Paste the printed file into numbers.tex on Overleaf (as
a tracked change), never upload it.

Writes RESULTS_DIR/paper_numbers/numbers_<TAG>.tex.
"""

import json
import re

import pandas as pd

from ephys_atlas.paths import RESULTS_DIR

# %% User settings --------------------------------------------------------------------------------
TAG = "1.0.0"  # model release whose numbers the paper reports
VINTAGE = "2026_W50"  # data release of the dataset counts (dataset_numbers.py)
NUMBERS = RESULTS_DIR / "paper_numbers"
DATASET_NUMBERS = NUMBERS / f"dataset_numbers_{VINTAGE}.json"
PAPER_NUMBERS = NUMBERS / f"paper_numbers_{TAG}.json"
OUT = NUMBERS / f"numbers_{TAG}.tex"
# Dataset-wide alignment (ibleatools scripts/run_alignment_dataset.py --methods histology) of the release.
DATASET_ALIGNMENT = RESULTS_DIR / "alignment" / f"dataset_{TAG}" / "alignment_metrics.csv"
CANDIDATE_UM = 500  # an insertion is a potential misplacement from this median channel distance

# Counts that dataset_numbers.py and paper_numbers.py do not compute yet: value and source.
NOT_YET_COMPUTED = {
    "NMajorFeatureCount": (43, "channel features used by the interpolation model"),
    "NAuxiliaryFeatureCount": (11, "auxiliary channel features"),
    "NUnpublishedCount": (289, "insertions in neither the BWM nor the repeated-site release (Alyx tags, 2026-11-12)"),
}


def fmt(n: int) -> str:
    """Thousands separated by commas, as in the text (1,049)."""
    return f"{int(n):,}"


def paper_row(rows, section_start, quantity):
    """Value of the paper_numbers row whose section starts with ``section_start``."""
    hits = [r["value"] for r in rows if r["section"].startswith(section_start) and r["quantity"] == quantity]
    if len(hits) != 1:
        raise ValueError(f"{len(hits)} rows for {section_start!r} / {quantity!r}")
    return hits[0]


def sparse_channel_count(rows) -> int:
    """Test channels with at most two training insertions within 500 um, from the paper_numbers section title."""
    counts = {int(m.group(1).replace(",", "")) for r in rows
              if (m := re.match(r"R2, release, sparse test channels \(([\d,]+) channels", r["section"]))}
    if len(counts) != 1:
        raise ValueError(f"sparse channel counts in paper_numbers: {counts}")
    return counts.pop()


def candidate_count() -> int:
    """Insertions of the release aligned CANDIDATE_UM or more from their recorded positions."""
    m = pd.read_csv(DATASET_ALIGNMENT)
    m = m[m["method"] == "histology"]
    return int((m["median_distance_um"] >= CANDIDATE_UM).sum())


def main():
    d = json.loads(DATASET_NUMBERS.read_text())
    p = json.loads(PAPER_NUMBERS.read_text())
    macros = {
        "NReleaseInsertionCount": (d["insertions_in_release"], "insertions of the release"),
        "NHistologyOnlyCount": (
            d["histology_only"],
            "insertions of the release whose channels were placed along the histology track without an "
            "electrophysiological alignment",
        ),
        "NInsertionCount": (d["NInsertionCount"], "insertions that pass the quality control (L3)"),
        "NBadInsertionCount": (d["excluded_qc"], "insertions marked bad by the quality control (L3)"),
        "NTestInsertionCount": (d["split"]["test_pids"], "test insertions of the channel-level model"),
        "NSessionCount": (d["NSessionCount"], "sessions of the insertions that pass the quality control"),
        "NLabCount": (d["NLabCount"], "laboratories"),
        "NChannelCount": (d["NChannelCount"], "channels of the insertions that pass the quality control"),
        "NRegionCount": (d["NRegionCount"], d.get("region_count_definition", "Allen regions with a channel")),
        "NTestChannelCount": (d["test_channels"], "channels of the test insertions"),
        "NCeilingChannelCount": (
            paper_row(p, "ceiling set", "test channels"),
            "test channels with a channel of another mouse within 50 um",
        ),
        "NSparseChannelCount": (sparse_channel_count(p), "test channels with at most two training insertions within 500 um"),
        "NCandidateCount": (candidate_count(), f"insertions placed >= {CANDIDATE_UM} um from their recorded positions (dataset-wide alignment)"),
        "NUnitCount": (d["NUnitCount"], "spike-sorted units of the unit-level model"),
        "NUnitInsertionCount": (d["unit_insertions"], "insertions with spike-sorted units"),
        "NUnitTrainingCount": (d["units_train"][0], "training units of the unit-level model"),
        "NUnitValidationCount": (d["units_validation"][0], "validation units of the unit-level model"),
        "NUnitTestCount": (d["units_test"][0], "test units of the unit-level model"),
        "NMouseCount": (d["NMouseCount"], "mice of the insertions that pass the quality control (STAR Methods, Mice)"),
        "NTestMouseCount": (d["test_mice"], "mice of the test insertions of the channel-level split"),
        "NBWMInsertionCount": (d["bwm_insertions"], "insertions of the release that belong to the Brain-Wide Map release"),
    }
    for name, (value, source) in NOT_YET_COMPUTED.items():
        macros[name] = (value, source + " [not yet computed by paper_numbers.py]")
    lines = [
        "% Counts quoted in main_cell.tex and supplemental_information_cell.tex (loaded by \\input{numbers}).",
        f"% Written by paper-ephys-atlas scripts/write_numbers_tex.py for release {TAG}; do not edit by hand.",
        "\\usepackage{xspace}",
    ]
    for name, (value, source) in macros.items():
        lines.append(f"\\newcommand{{\\{name}}}{{{fmt(value)}\\xspace}} % {source}")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)
    print(f"Wrote {OUT}")
    print("Not yet computed by paper_numbers.py (check before upload): " + ", ".join(NOT_YET_COMPUTED))


if __name__ == "__main__":
    main()
