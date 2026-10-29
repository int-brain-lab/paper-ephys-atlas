"""Every number the paper quotes, computed from the outputs of the release, with one definition each.

Definitions (the same everywhere in the paper):
- channel distance of an insertion: the median Euclidean distance between the estimated and the
  recorded (manually aligned) positions of its channels with a signal (``median_distance_um`` of
  ``ephysatlas.alignment.metrics``);
- Cosmos / Beryl accuracy of an insertion: the fraction of its channels whose estimated position
  lies in the region of its recorded position;
- every alignment and localization score is reported as the median over insertions;
- high-confidence / low-confidence channels: alignment-confidence probability of being well aligned
  at least / below 0.5; the same scores over those channels;
- held-out R2: per feature over all test channels, in feature units, test values clipped to the
  training percentiles; averaged over the features of a group without weighting.
Each method is scored on every test insertion it can align: the histology-based alignment on all
180, the ephys-only localization and the planned trajectory on the 179 with a usable plan. Every
alignment number comes from the ibleatools runner (scripts/run_alignment_heldout.py,
run_alignment_dataset.py). Comparisons are differences of medians with 95% bootstrap confidence
intervals (insertions resampled, jointly for the two methods of a paired comparison); no test
statistic or p-value is reported.

Prints a table and writes RESULTS_DIR/paper_numbers/paper_numbers_<tag>.json.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from ephys_atlas.paths import RESULTS_DIR

# %% User settings --------------------------------------------------------------------------------
TAG = "2026_W44"  # channel- and unit-level releases
VINTAGE = "2026_W42"  # feature release
QC_LEVEL = "L3"
DISTANCE = "median_distance_um"  # channel distance of an insertion: the median over its channels
N_BOOT = 10_000  # bootstrap resamples of the confidence intervals
SEED = 0
ALIGN = RESULTS_DIR / "alignment"
HELDOUT = ALIGN / f"heldout_{TAG}" / "alignment_metrics.csv"
HELDOUT_UNIT = ALIGN / f"heldout_{TAG}_unit_{TAG}" / "alignment_metrics.csv"
DATASET = ALIGN / f"dataset_{TAG}" / "alignment_metrics.csv"
SINGLE_MODEL = ALIGN / f"single_model_{TAG}"
QC_DIR = RESULTS_DIR / "qc" / VINTAGE
RETRAIN = QC_DIR / "v5" / "retrain"
FIGURES = RESULTS_DIR / "figures"
UNIT_SUMMARY = RESULTS_DIR / "unit_level_model_results" / TAG / "summary.json"
DATASET_NUMBERS = RESULTS_DIR / "paper_numbers" / f"dataset_numbers_{TAG}.json"
OUT = RESULTS_DIR / "paper_numbers" / f"paper_numbers_{TAG}.json"
# Outputs older than the channel-level release were made with an earlier release: never read.
RELEASE_TIME = (RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{TAG}_encoder" / "checksums.json").stat().st_mtime
SCORES = ("cosmos_acc", "beryl_acc", DISTANCE)

rows = []


def current(path) -> bool:
    """``path`` exists and was written after the release (stale outputs are reported and skipped)."""
    path = Path(path)
    if not path.exists():
        return False
    if path.stat().st_mtime < RELEASE_TIME:
        print(f"[paper_numbers] skipping {path}: older than the {TAG} release")
        return False
    return True


def put(section, name, value, source, fmt="{:.3f}"):
    rows.append(dict(section=section, quantity=name, value=value, text=fmt.format(value) if isinstance(value, (int, float, np.floating, np.integer)) else str(value), source=str(source)))


def med(s):
    return float(np.nanmedian(s))


def fmt_of(column):
    return "{:.0f}" if "distance" in column else "{:.3f}"


def median_difference(a: pd.Series, b: pd.Series, paired: bool):
    """``median(a) - median(b)``, each over every insertion it has (the medians the paper reports),
    and its 95% bootstrap interval. Paired (two methods on the same test insertions): the union of
    their insertions is resampled once for both; otherwise each group is resampled on its own."""
    a, b = a.dropna(), b.dropna()
    rng = np.random.default_rng(SEED)
    if paired:
        union = a.index.union(b.index)
        av, bv = a.reindex(union).to_numpy(float), b.reindex(union).to_numpy(float)
        idx = rng.integers(0, len(union), (N_BOOT, len(union)))
        boot = np.nanmedian(av[idx], axis=1) - np.nanmedian(bv[idx], axis=1)
    else:
        av, bv = a.to_numpy(float), b.to_numpy(float)
        boot = (np.median(av[rng.integers(0, len(av), (N_BOOT, len(av)))], axis=1)
                - np.median(bv[rng.integers(0, len(bv), (N_BOOT, len(bv)))], axis=1))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(a.median() - b.median()), float(lo), float(hi)


def put_difference(section, name, a, b, source, column, paired=True):
    d, lo, hi = median_difference(a, b, paired)
    f = "{:+.0f}" if "distance" in column else "{:+.3f}"
    put(section, f"{name}: difference of medians [95% CI] (n = {a.notna().sum()} / {b.notna().sum()})",
        f"{f.format(d)} [{f.format(lo)}, {f.format(hi)}]", source, "{}")


def scored(path, method):
    """Per insertion (index), the runner's metrics of ``method`` on every insertion it scored."""
    m = pd.read_csv(path)
    return m[m["method"].eq(method) & m["error"].isna()].set_index("pid")


def main():
    # ----- dataset -----
    if current(DATASET_NUMBERS):
        d = json.loads(DATASET_NUMBERS.read_text())
        for k in ("NInsertionCount", "NSessionCount", "NLabCount", "NChannelCount", "NRegionCount", "NUnitCount",
                  "insertions_in_release", "excluded_qc"):
            if k in d:
                put("dataset", k, d[k], DATASET_NUMBERS, "{:,}")
        for k in ("split", "units_train", "units_validation", "units_test"):
            if k in d:
                put("dataset", k, d[k], DATASET_NUMBERS, "{}")

    # ----- QC (Figure S1) -----
    sys.path.insert(0, str(Path(__file__).resolve().parent / "figures"))
    from supp_fig_qc import failed_groups

    q = pd.read_parquet(QC_DIR / "qc_levels.pqt")
    for L in ("L1", "L2", "L3", "L4", "L5"):
        put("qc", f"{L} bad", int(q[f"{L}_bad"].sum()), QC_DIR / "qc_levels.pqt", "{:,}")
        put("qc", f"{L} review", int(q[f"{L}_review"].sum()), QC_DIR / "qc_levels.pqt", "{:,}")
    groups = failed_groups(q, QC_LEVEL)
    put("qc", f"{QC_LEVEL} bad failing a test of each group (band / signal / position)", groups.sum().to_dict(),
        QC_DIR / "qc_levels.pqt", "{}")
    put("qc", f"{QC_LEVEL} bad failing tests of one group only", groups[groups.sum(axis=1).eq(1)].sum().to_dict(),
        QC_DIR / "qc_levels.pqt", "{}")
    unit_excluded = q[f"{QC_LEVEL}_bad"] & (q[f"{QC_LEVEL}_alignment"] | q[f"{QC_LEVEL}_ap"] | q[f"{QC_LEVEL}_waveform"])
    put("qc", f"{QC_LEVEL} bad for positions, AP or waveforms (unit-model exclusion)", int(unit_excluded.sum()),
        QC_DIR / "qc_levels.pqt", "{:,}")
    put("qc", f"{QC_LEVEL} bad for the LF band only", int((q[f"{QC_LEVEL}_bad"] & ~unit_excluded).sum()),
        QC_DIR / "qc_levels.pqt", "{:,}")

    # ----- planted problems (Figure S1d; Methods, Calibration with planted problems) -----
    from supp_fig_qc import FAKES_TABLE, planted_rates

    fakes = pd.read_parquet(FAKES_TABLE)
    for L in ("L2", QC_LEVEL):
        r = planted_rates(q, fakes, L)
        for kind, row in r.iterrows():
            put("planted", f"{L} {kind}: marked bad % [95% CI]; minus as recorded, points [95% CI] (n = {row.n:.0f})",
                f"{row.rate:.1f} [{row.lo:.1f}, {row.hi:.1f}]; {row['diff']:+.1f} [{row.diff_lo:+.1f}, {row.diff_hi:+.1f}]",
                FAKES_TABLE, "{}")

    # ----- choice of the level (per-level retraining; Methods) -----
    if (RETRAIN / "r2_levels.csv").exists():
        r = pd.read_csv(RETRAIN / "r2_levels.csv").set_index("model")
        for L in ("L1", "L2", "L3", "L4", "L5"):
            put("level choice", f"{L}: R2 change vs no QC [95% CI] (146 common test insertions)",
                f"{r.loc[L, 'delta_common']:+.3f} [{r.loc[L, 'lo_common']:+.3f}, {r.loc[L, 'hi_common']:+.3f}]",
                RETRAIN / "r2_levels.csv", "{}")
        post = pd.read_csv(RETRAIN / "r2_posthoc.csv").set_index("level")
        put("level choice", f"no-QC model, R2 of test insertions pass / bad at {QC_LEVEL}",
            f"{post.loc[QC_LEVEL, 'r2_pass']:.3f} ({post.loc[QC_LEVEL, 'n_pass']}) / "
            f"{post.loc[QC_LEVEL, 'r2_fail']:.3f} ({post.loc[QC_LEVEL, 'n_fail']})", RETRAIN / "r2_posthoc.csv", "{}")
        al = pd.read_csv(RETRAIN / "alignment_metrics_v5.csv")
        al = al[al["model"].eq("none") & al["error"].isna()].set_index("pid")
        bad = q[f"{QC_LEVEL}_bad"].reindex(al.index).fillna(False).astype(bool)
        put("level choice", f"no-QC model, alignment distance of test insertions pass / bad at {QC_LEVEL}",
            f"{med(al.loc[~bad, DISTANCE]):.0f} ({int((~bad).sum())}) / {med(al.loc[bad, DISTANCE]):.0f} ({int(bad.sum())})",
            RETRAIN / "alignment_metrics_v5.csv", "{}")

    # ----- channel-level model (Figure 2d, Table S2: supp_fig1.py) -----
    scores = FIGURES / "interpolation_model_ablation_scores.csv"
    if current(scores):
        from ephysatlas.spatial_encoder.utils import FEATURE_GROUPS

        s = pd.read_csv(scores)
        group_of = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
        s["group"] = s["feature"].map(group_of)
        for method, g in s.groupby("method"):
            put("R2", f"{method}: all", float(g["r2"].mean()), scores)
            for grp, gg in g.groupby("group"):
                put("R2", f"{method}: {grp}", float(gg["r2"].mean()), scores)
    seeds = FIGURES / "context_ablation_seeds.csv"
    if current(seeds):
        s = pd.read_csv(seeds)
        per = s.groupby(["context", "seed"])["r2"].mean().groupby("context")
        for ctx, v in per:
            put("R2 seeds", f"{ctx}: mean ± SD over seeds", f"{v.mean():.3f} ± {v.std():.3f}", seeds, "{}")

    # ----- histology-based alignment and ephys-only localization (Figures 6, 7) -----
    if current(HELDOUT):
        h, e = scored(HELDOUT, "histology"), scored(HELDOUT, "ephys_only")
        for method, g in (("histology", h), ("ephys_only", e)):
            put("alignment", f"{method}: n insertions", len(g), HELDOUT, "{}")
            for c in SCORES + ("cosmos_acc_high_conf", "beryl_acc_high_conf", "cosmos_acc_low_conf", "beryl_acc_low_conf",
                               f"{DISTANCE}_high_conf"):
                put("alignment", f"{method}: median {c}", med(g[c]), HELDOUT, fmt_of(c))
        plan = h.loc[e.index]  # the planned trajectory, on the insertions with a usable plan
        for c in SCORES:
            put("alignment", f"planned ({len(plan)}): median {c}", med(plan[f"planned_{c}"]), HELDOUT, fmt_of(c))
            put_difference("alignment", f"ephys_only - planned, {c}", e[c], plan.loc[e.index, f"planned_{c}"], HELDOUT, c)
            put_difference("alignment", f"ephys_only - histology, {c}", e[c], h[c], HELDOUT, c)
        win = (e[DISTANCE] < plan.loc[e.index, f"planned_{DISTANCE}"]).mean()
        put("alignment", "ephys_only closer than the plan: fraction of insertions", float(win), HELDOUT, "{:.2f}")

    # ----- unit-level evidence (Figure S6) -----
    if current(HELDOUT_UNIT):
        m = pd.read_csv(HELDOUT_UNIT)
        # An insertion without units keeps its channel-only alignment (as in supp_fig6.py).
        no_units = m.loc[m["method"].eq("histology_unit") & m["error"].fillna("").str.contains("no unit evidence"), "pid"]
        put("unit evidence", "insertions without units (channel-only alignment kept)", len(no_units), HELDOUT_UNIT, "{}")
        h = m[m["method"].eq("histology") & m["error"].isna()].set_index("pid")
        u = m[m["method"].eq("histology_unit") & m["error"].isna()].set_index("pid")
        u = pd.concat([u, h.loc[h.index.intersection(no_units)]])
        both = h.index.intersection(u.index)
        for c in SCORES + ("cosmos_acc_high_conf", "beryl_acc_high_conf", f"{DISTANCE}_high_conf"):
            a, b = u.loc[both, c], h.loc[both, c]
            ok = a.notna() & b.notna()
            put("unit evidence", f"{c}: median channel only / channel + unit (n = {int(ok.sum())})",
                f"{fmt_of(c).format(med(b[ok]))} / {fmt_of(c).format(med(a[ok]))}", HELDOUT_UNIT, "{}")
            put_difference("unit evidence", f"channel + unit - channel only, {c}", a[ok], b[ok], HELDOUT_UNIT, c)

    # ----- every insertion by QC status (Figure S7) -----
    if current(DATASET):
        m = scored(DATASET, "histology")
        bad = q[f"{QC_LEVEL}_bad"].reindex(m.index).fillna(False).astype(bool)
        split = json.loads((QC_DIR / "v5" / "split_v5.json").read_text())
        test = m.index.isin(split["test_pids"])
        put("dataset-wide", "n pass / bad", f"{int((~bad).sum())} / {int(bad.sum())}", DATASET, "{}")
        for c in SCORES:
            put("dataset-wide", f"{c}: median all / QC pass / bad",
                f"{fmt_of(c).format(med(m[c]))} / {fmt_of(c).format(med(m.loc[~bad, c]))} / {fmt_of(c).format(med(m.loc[bad, c]))}",
                DATASET, "{}")
            put_difference("dataset-wide", f"QC bad - QC pass, {c}", m.loc[bad, c], m.loc[~bad, c], DATASET, c, paired=False)
            put("dataset-wide", f"test insertions, {c}: median QC pass / bad",
                f"{fmt_of(c).format(med(m.loc[test & ~bad, c]))} / {fmt_of(c).format(med(m.loc[test & bad, c]))}",
                DATASET, "{}")
            put_difference("dataset-wide", f"test insertions, QC bad - QC pass, {c}", m.loc[test & bad, c],
                           m.loc[test & ~bad, c], DATASET, c, paired=False)
        from supp_fig_alignment_qc import load_table, relocation_groups

        dtab = load_table()
        _, masks = relocation_groups(dtab)
        put("dataset-wide", "QC pass moved > 200 um (with a typicality score)", int(masks["moved_pass"].sum()), DATASET, "{}")
        put("dataset-wide", "relocation check: flagged / of which QC bad",
            f"{int(masks['relocation'].sum())} / {int((masks['relocation'] & dtab['bad']).sum())}", DATASET, "{}")

    # ----- one model for both settings -----
    tuned = SINGLE_MODEL / "single_model_tuned_metrics.csv"
    if current(SINGLE_MODEL / "single_model_metrics.csv") and current(HELDOUT):
        sm = pd.concat([pd.read_csv(SINGLE_MODEL / "single_model_metrics.csv")]
                       + ([pd.read_csv(tuned)] if tuned.exists() else []), ignore_index=True)
        sm = sm[sm["error"].fillna("").eq("")]
        h = scored(HELDOUT, "histology")
        for method, g in sm.groupby("method"):
            g = g.set_index("pid")
            put("single model", f"{method}: n; median Cosmos; Beryl; distance",
                f"{len(g)}; {med(g['cosmos_acc']):.3f}; {med(g['beryl_acc']):.3f}; {med(g[DISTANCE]):.0f}", SINGLE_MODEL, "{}")
            for c in SCORES:
                put_difference("single model", f"{method} - histology, {c}", g[c], h[c], SINGLE_MODEL, c)
        if (SINGLE_MODEL / "prior_weight_chosen.json").exists():
            put("single model", "validation-chosen T", json.loads((SINGLE_MODEL / "prior_weight_chosen.json").read_text())["T"],
                SINGLE_MODEL, "{}")

    # ----- unit-level model -----
    if current(UNIT_SUMMARY):
        u = json.loads(UNIT_SUMMARY.read_text())
        nll = u["heldout_basic_test"]["latent_nll"]
        put("unit", "latent NLL, context weights", nll["context_weights"], UNIT_SUMMARY, "{:.2f}")
        put("unit", "latent NLL, brain-wide weights", nll["brain_wide_weights"], UNIT_SUMMARY, "{:.2f}")
        put("unit", "likelihood ratio per unit", float(np.exp(nll["context_improvement"])), UNIT_SUMMARY, "{:.2f}")
        put("unit", "split counts", u["split_counts"], UNIT_SUMMARY, "{}")

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_colwidth", 110, "display.max_rows", 500)
    print(table[["section", "quantity", "text"]].to_string(index=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1, default=str))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
