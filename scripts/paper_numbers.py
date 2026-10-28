"""Every number the paper quotes, computed from the outputs of the release, with one definition each.

Definitions (the same everywhere in the paper):
- channel distance of an insertion: the mean Euclidean distance between the estimated and the
  recorded (manually aligned) positions of its channels with a signal; reported as the median over
  insertions (``mean_distance_um`` of ``ephysatlas.alignment.metrics``);
- Cosmos / Beryl accuracy of an insertion: the fraction of its channels whose estimated position
  lies in the region of its recorded position; reported as the median over insertions;
- high-confidence / suspicious channels: alignment-confidence probability of being well aligned at
  least / below 0.5; the accuracies over those channels, median over insertions;
- held-out R2: per feature over all test channels, in feature units, test values clipped to the
  training percentiles; averaged over the features of a group without weighting.
Every alignment number comes from the ibleatools runner (scripts/run_alignment_heldout.py,
run_alignment_dataset.py). Paired comparisons: two-sided Wilcoxon signed-rank tests; pass/fail
comparisons: two-sided Mann-Whitney U tests.

Prints a table and writes RESULTS_DIR/paper_numbers/paper_numbers_<tag>.json.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, wilcoxon

from ephys_atlas.paths import RESULTS_DIR

# %% User settings --------------------------------------------------------------------------------
TAG = "2026_W44"  # channel- and unit-level releases
VINTAGE = "2026_W42"  # feature release
QC_LEVEL = "L3"
ALIGN = RESULTS_DIR / "alignment"
HELDOUT = ALIGN / f"heldout_{TAG}" / "alignment_metrics.csv"
HELDOUT_UNIT = ALIGN / f"heldout_{TAG}_unit_{TAG}" / "alignment_metrics.csv"
DATASET = ALIGN / f"dataset_{TAG}" / "alignment_metrics.csv"
REALIGN = ALIGN / f"realign_training_{TAG}"
SINGLE_MODEL = ALIGN / f"single_model_{TAG}"
QC_DIR = RESULTS_DIR / "qc" / VINTAGE
FIGURES = RESULTS_DIR / "figures"
UNIT_SUMMARY = RESULTS_DIR / "unit_level_model_results" / TAG / "summary.json"
DATASET_NUMBERS = RESULTS_DIR / "paper_numbers" / f"dataset_numbers_{TAG}.json"
OUT = RESULTS_DIR / "paper_numbers" / f"paper_numbers_{TAG}.json"
# Outputs older than the channel-level release were made with an earlier release: never read.
RELEASE_TIME = (RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{TAG}_encoder" / "checksums.json").stat().st_mtime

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


def runner_metrics(path, methods):
    m = pd.read_csv(path)
    m = m[m["method"].isin(methods) & m["error"].isna()]
    paired = m.groupby("pid")["method"].nunique() == len(methods)
    return m[m["pid"].isin(paired.index[paired])]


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

    # ----- QC -----
    q = pd.read_parquet(QC_DIR / "qc_levels.pqt")
    for L in ("L1", "L2", "L3", "L4", "L5"):
        put("qc", f"{L} bad", int(q[f"{L}_bad"].sum()), QC_DIR / "qc_levels.pqt", "{:,}")
    put("qc", f"{QC_LEVEL} bad types", q.loc[q[f"{QC_LEVEL}_bad"], f"{QC_LEVEL}_bad_type"].value_counts().to_dict(),
        QC_DIR / "qc_levels.pqt", "{}")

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
        # Each method on every insertion it scored; the comparisons on the insertions both scored.
        allm = pd.read_csv(HELDOUT)
        allm = allm[allm["error"].isna()]
        m = runner_metrics(HELDOUT, ("histology", "ephys_only"))
        for method in ("histology", "ephys_only"):
            g = allm[allm["method"].eq(method)]
            put("alignment", f"{method}: n insertions", len(g), HELDOUT, "{}")
            for c in ("cosmos_acc", "beryl_acc", "mean_distance_um", "cosmos_acc_high_conf", "beryl_acc_high_conf",
                      "cosmos_acc_low_conf", "beryl_acc_low_conf"):
                put("alignment", f"{method}: median {c}", med(g[c]), HELDOUT, "{:.0f}" if "distance" in c else "{:.3f}")
        h = m[m["method"].eq("histology")]
        put("alignment", "paired with ephys-only: n insertions", len(h), HELDOUT, "{}")
        for c in ("cosmos_acc", "beryl_acc", "mean_distance_um"):
            put("alignment", f"planned (paired): median {c}", med(h[f"planned_{c}"]), HELDOUT, "{:.0f}" if "distance" in c else "{:.3f}")
            put("alignment", f"histology (paired): median {c}", med(h[c]), HELDOUT, "{:.0f}" if "distance" in c else "{:.3f}")
        w = {c: m.pivot(index="pid", columns="method", values=c) for c in ("cosmos_acc", "beryl_acc", "mean_distance_um")}
        plan = h.set_index("pid")
        for c, wide in w.items():
            put("alignment", f"ephys_only vs histology: Wilcoxon p ({c})", wilcoxon(wide["ephys_only"], wide["histology"]).pvalue, HELDOUT, "{:.1e}")
            put("alignment", f"ephys_only vs planned: Wilcoxon p ({c})",
                wilcoxon(wide["ephys_only"], plan.loc[wide.index, f"planned_{c}"]).pvalue, HELDOUT, "{:.1e}")

    # ----- unit-level evidence (Figure S6) -----
    if current(HELDOUT_UNIT):
        m = runner_metrics(HELDOUT_UNIT, ("histology", "histology_unit"))
        for c in ("mean_distance_um", "cosmos_acc", "beryl_acc", "mean_distance_um_high_conf", "cosmos_acc_high_conf",
                  "beryl_acc_high_conf"):
            wide = m.pivot(index="pid", columns="method", values=c).dropna()
            put("unit evidence", f"{c}: n", len(wide), HELDOUT_UNIT, "{}")
            for method in ("histology", "histology_unit"):
                put("unit evidence", f"{c}: median {method}", med(wide[method]), HELDOUT_UNIT, "{:.0f}" if "distance" in c else "{:.3f}")
            put("unit evidence", f"{c}: Wilcoxon p", wilcoxon(wide["histology"], wide["histology_unit"]).pvalue, HELDOUT_UNIT, "{:.2f}")

    # ----- every insertion by QC status (Figure S7) -----
    if current(DATASET):
        m = runner_metrics(DATASET, ("histology",)).set_index("pid")
        bad = q[f"{QC_LEVEL}_bad"].reindex(m.index).fillna(False).astype(bool)
        for c in ("cosmos_acc", "beryl_acc", "mean_distance_um"):
            put("dataset-wide", f"{c}: median QC pass / bad", f"{med(m.loc[~bad, c]):.3f} / {med(m.loc[bad, c]):.3f}", DATASET, "{}")
            put("dataset-wide", f"{c}: Mann-Whitney p", mannwhitneyu(m.loc[~bad, c], m.loc[bad, c]).pvalue, DATASET, "{:.1e}")
        put("dataset-wide", "n pass / bad", f"{int((~bad).sum())} / {int(bad.sum())}", DATASET, "{}")

    # ----- re-alignment experiment (Figure S7g-h) -----
    for name in ("r2_realign.csv", "alignment_realign_summary.csv"):
        path = REALIGN / name
        if current(path):
            t = pd.read_csv(path)
            for _, r in t.iterrows():
                for c in t.columns:
                    if c != "model":
                        put("realign", f"{r['model']}: {c}", r[c], path, "{:.4f}" if isinstance(r[c], float) else "{}")
    if current(REALIGN / "realignment_moves.json"):
        put("realign", "moves", json.loads((REALIGN / "realignment_moves.json").read_text()), REALIGN, "{}")

    # ----- one model for both settings -----
    if current(SINGLE_MODEL / "table_main.csv"):
        t = pd.read_csv(SINGLE_MODEL / "table_main.csv")
        for _, r in t.iterrows():
            put("single model", r["method"], f"{r['Cosmos acc.']}; {r['Beryl acc.']}; {r['Mean dist. (um)']}", SINGLE_MODEL, "{}")
        tests = pd.read_csv(SINGLE_MODEL / "tests.csv")
        for _, r in tests[tests["reference"].eq("histology")].iterrows():
            put("single model", f"{r['variant']} vs histology, {r['metric']}: p", r["p_value"], SINGLE_MODEL, "{:.2g}")

    # ----- unit-level model -----
    if current(UNIT_SUMMARY):
        u = json.loads(UNIT_SUMMARY.read_text())
        nll = u["heldout_basic_test"]["latent_nll"]
        put("unit", "latent NLL, context weights", nll["context_weights"], UNIT_SUMMARY, "{:.2f}")
        put("unit", "latent NLL, brain-wide weights", nll["brain_wide_weights"], UNIT_SUMMARY, "{:.2f}")
        put("unit", "likelihood ratio per unit", float(np.exp(nll["context_improvement"])), UNIT_SUMMARY, "{:.2f}")
        put("unit", "split counts", u["split_counts"], UNIT_SUMMARY, "{}")

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250, "display.max_colwidth", 90, "display.max_rows", 500)
    print(table[["section", "quantity", "text"]].to_string(index=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rows, indent=1, default=str))
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
