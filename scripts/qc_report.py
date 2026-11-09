"""A report of the insertion QC for looking through its decisions: ``RESULTS_DIR/qc/<vintage>/summary/``.

``summary.md``: the rule, what each level marks, about a hundred example insertions ordered by the
first level that marks them, each with its figure, and the table of every insertion marked at L1 to
L3. ``all_insertions.csv``: every insertion with its first level, tests and z-scores.

Needs the release's features, and ibleatools with ``ephysatlas.qc``. About three minutes.
"""

import numpy as np
import pandas as pd
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "figures"))
from _release import CHANNEL_MODEL_TAG, VINTAGE  # noqa: E402  (first: it sets the Cosmos colors of the atlas)
from qc_filter import LEVEL_LIMITS, PLANTED_TABLE, QC_TABLE, planted_rates  # noqa: E402

QC_DIR = RESULTS_DIR / "qc" / VINTAGE
RETRAIN = QC_DIR / f"retrain_levels_{CHANNEL_MODEL_TAG}"  # scripts/qc_retraining at the released model version
OUT = QC_DIR / "summary"
PREVIOUS = QC_DIR / "v5" / "qc_levels.pqt"  # the previous QC, to compare with
TABLE_LEVELS = ("L1", "L2", "L3")  # the insertions listed at the end


def post_hoc(q: pd.DataFrame) -> pd.DataFrame:
    """Per level: R2 and alignment distance of the held-out insertions of the model trained without QC."""
    sums = np.load(RETRAIN / "sums" / "none.npz", allow_pickle=True)
    test = sums["pids"].astype(str)
    al = pd.read_csv(RETRAIN / "alignment_metrics.csv")
    al = al[al["model"].eq("none") & al["error"].isna()].set_index("pid")["median_distance_um"].reindex(test).to_numpy(float)

    def r2(m):
        n, a, b, res = (sums[k][m] for k in ("n", "s1", "s2", "res"))
        return float(np.nanmean(1 - res.sum(axis=0) / (b.sum(axis=0) - a.sum(axis=0) ** 2 / n.sum())))

    rows = []
    for L in LEVEL_LIMITS:
        bad = q[f"{L}_bad"].reindex(test).fillna(False).to_numpy(bool)
        rows.append(
            {
                "Level": L,
                "Held-out marked": f"{bad.sum()} of {len(test)}",
                "R², marked": f"{r2(bad):.2f}",
                "R², others": f"{r2(~bad):.2f}",
                "Alignment distance, marked (µm)": f"{np.nanmedian(al[bad]):.0f}",
                "Alignment distance, others (µm)": f"{np.nanmedian(al[~bad]):.0f}",
            }
        )
    return pd.DataFrame(rows)


def md_table(df: pd.DataFrame) -> str:
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    rule = "|" + "---|" * len(df.columns)
    rows = ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.to_numpy()]
    return "\n".join([head, rule, *rows])


def tests_text(row) -> str:
    """The tests an insertion fails at its first level, with their z-scores."""
    level = row["first_level"]
    if not level:
        return ""
    out = []
    for t in str(row[f"{level}_failed"]).split(";"):
        z = row.get(f"z_{t}")
        if t == "track":
            out.append(f"track ({row['track_rank']:.2f})")
        else:
            out.append(f"{t} ({z:.1f})" if z is not None and np.isfinite(z) else t)
    return ", ".join(out)


def main():
    from iblatlas.atlas import AllenAtlas

    from ephysatlas.qc import pipeline as qp
    from ephysatlas.qc.cases import pick_examples
    from ephysatlas.qc.data import QCDataset
    from ephysatlas.qc.regions import bin_dataset

    OUT.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(QC_TABLE)
    q["first_level"] = q["first_level"].fillna("")
    planted = pd.read_parquet(PLANTED_TABLE)
    prev = pd.read_parquet(PREVIOUS).reindex(q.index)
    previous_first = pd.Series("", index=q.index, dtype=object)
    for L in reversed(tuple(LEVEL_LIMITS)):
        previous_first = previous_first.where(~prev[f"{L}_bad"].fillna(False).astype(bool), L)
    labs = pd.read_parquet(DATA_DIR / "alignment" / "insertion_sessions.pqt").set_index("pid")["lab"]

    s = qp.QCSettings(vintage=VINTAGE, out_dir=QC_DIR)
    ba = AllenAtlas()
    ds = QCDataset.load(VINTAGE)
    bins = bin_dataset(ds)
    pids = pick_examples(q)
    marked = [str(p) for p in q.index[q["first_level"].ne("")]]  # every marked insertion gets a figure
    figures = list(dict.fromkeys(pids + marked))
    qp.stage_examples(ds, bins, s, ba, qp.build_reference(bins, ba), pids=figures, out_dir=OUT / "examples", overwrite=True)

    table = pd.DataFrame(
        {
            "first_level": q["first_level"],
            "tests": [tests_text(r) for _, r in q.iterrows()],
            "lab": labs.reindex(q.index),
            "previous_filter_first_level": previous_first,
        }
    )
    table = pd.concat([table, q.filter(regex="^z_").round(2), q[["track_rank", "swap_gain", "dead_fraction"]].round(3)], axis=1)
    order = table.assign(key=table["first_level"].replace("", "Z")).sort_values(["key", "tests"]).index
    table.loc[order].rename_axis("pid").to_csv(OUT / "all_insertions.csv")

    levels = []
    for L, (k, k_position, k_track) in LEVEL_LIMITS.items():
        r = planted_rates(q, planted, L)["rate"]
        levels.append(
            {
                "Level": L,
                "Band test beyond": k,
                "Position test beyond": k_position,
                "Track rank beyond": k_track,
                "Marked bad": f"{int(q[f'{L}_bad'].sum())} ({100 * q[f'{L}_bad'].mean():.1f}%)",
                "First marked here": int(q["first_level"].eq(L).sum()),
                **{name: f"{v:.0f}%" for name, v in r.items()},
            }
        )

    text = [
        "# Insertion quality control: summary",
        "",
        f"Feature release {VINTAGE}: {len(q):,} insertions. Every insertion below is judged from the data alone.",
        "",
        "## The rule",
        "",
        "A probe is reduced to 100 µm depth bins and compared with what the other insertions record in the same brain "
        "regions (the finest Allen region that at least eight other insertions cover, else Beryl; the probe itself is "
        "left out). A bin's residual is in MADs of that feature in that region. An insertion is marked bad at a level "
        "when one of these tests is beyond the level's limits, as z-scores (`(x - median) / (1.4826 MAD)` over all "
        "insertions) except `track`:",
        "",
        "- `lf_level`, `ap_level`, `wf_level`: the band is unlike the other insertions in its regions;",
        "- `lf_shape`, `ap_shape`, `wf_shape`: the same along the probe, after removing the band's offset over the whole probe;",
        "- `depth`, `sideways`: the recording follows the regions better up to 2 mm deeper or shallower, or up to 1 mm "
        "sideways; these position tests have a limit of their own, because their z-scores have short tails;",
        "- `track`: the share of the other insertions' tracks that fit the recording as well as its own.",
        "",
        "A fit is how well the recording follows, along the probe, the profile expected from the regions it crosses: the "
        "correlation over the bins of each feature, averaged over the features of a band and then over the bands.",
        "",
        "Two tests have natural limits and fail at every level: `swap` (the probe and another probe of the mouse, at least "
        "1 mm away, both fit better swapped) and `channels` (at least a fifth of the channels dead or noisy).",
        "",
        "## What each level marks",
        "",
        "`As recorded` and the columns after it: 150 random insertions, and the same insertions with a problem planted, "
        "scored with the same tests.",
        "",
        md_table(pd.DataFrame(levels)),
        "",
        "Post hoc, on the 210 held-out insertions of a model trained without any QC (neither enters the QC):",
        "",
        md_table(post_hoc(q)),
        "",
        "## Examples",
        "",
        "About a hundred insertions, ordered by the first level that marks them. Every figure shows the same features, "
        "one row per band, from the top of the probe to its tip: what the probe recorded (black) against what the other "
        "insertions record in the same regions (gray, with their spread), then the feature furthest from it and how far "
        "every feature of the band is. A row follows for each test of position or channels the insertion fails: the "
        "regions at the better position and the fit at every position tried, or on every track; what is expected at the "
        "better position is then drawn in green on the rows of the bands, so a recording that follows green and not gray "
        "fits better there. For `channels`: which channels are dead or noisy, and each channel's signal. An insertion that "
        "no level marks shows the test of position closest to a limit, so a good fit can be seen too.",
        "",
    ]
    current = None
    for pid in pids:
        row = q.loc[pid]
        level = row["first_level"] or "not marked"
        if level != current:
            current = level
            n = int(q["first_level"].eq(row["first_level"]).sum())
            shown = sum(q.loc[p, "first_level"] == row["first_level"] for p in pids)
            title = f"First marked at {level}" if row["first_level"] else "Not marked at any level"
            text += [f"### {title} ({shown} of {n} shown)", ""]
        tests = tests_text(row)
        text += [
            f"**`{pid}`** — {level}" + (f": {tests}" if tests else "") + (f" — {labs.get(pid)}" if pid in labs.index else ""),
            "",
            f"![{pid}](examples/{pid}.png)",
            "",
        ]

    marked = table[table["first_level"].isin(TABLE_LEVELS)].copy()
    marked = marked.assign(pid=marked.index).sort_values(["first_level", "tests"])
    listing = marked[["pid", "first_level", "tests", "lab", "previous_filter_first_level"]]
    listing = listing.rename(columns={"first_level": "First level", "tests": "Tests (z)", "lab": "Lab", "previous_filter_first_level": "Previous filter"})
    listing["pid"] = "`" + listing["pid"] + "`"
    text += [
        f"## All {len(marked)} insertions marked at L1 to L3",
        "",
        "`Previous filter`: the first level of the previous QC that marked the insertion (empty: none did). Every "
        "insertion, marked or not, is in `all_insertions.csv`.",
        "",
        md_table(listing),
        "",
    ]
    (OUT / "summary.md").write_text("\n".join(text), encoding="utf-8")
    print(f"-> {OUT / 'summary.md'}: {len(pids)} examples, {len(marked)} insertions listed")


if __name__ == "__main__":
    main()
