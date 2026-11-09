"""Tables and paired tests for the single-model experiment (run after run_single_model.py).

Joins ``single_model_metrics.csv`` with the held-out results of the two published methods
(``heldout_<TAG>/alignment_metrics.csv``: ``histology`` = DTW on the squared-distance channel
cost, ``ephys_only`` = Student-t + plan prior + annealing) and writes:

- ``table_main.csv`` / ``table_sensitivity.csv``: median [IQR] per method on the common set;
- ``tests.csv``: paired two-sided Wilcoxon signed-rank tests of each variant vs ``histology`` and
  vs ``ephys_only`` (common set);
- ``tables.md``: the same as Markdown, plus failures, runtime and stretch diagnostics.
"""


import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from run_single_model import HELDOUT_DIR, HERE

HELDOUT = HELDOUT_DIR / "alignment_metrics.csv"

LABELS = {
    "histology": "Histology DTW (published; squared distance, 43 feat., channels, DTW)",
    "ephys_only": "Ephys-only (published; Student-t bins + plan prior, annealing)",
    "single_A": "A: Student-t bins on trace, offset + uniform stretch (no prior)",
    "single_B": "B: Student-t bins on trace, histology DTW",
    "single_A_prior": "A+prior: A with the ephys-only plan prior at the fitted temperature (T = 40; full ephys-only posterior on the trace)",
    "single_A_prior_Tval": "A+prior with T tuned on validation (prior weight chosen on the 90 validation insertions)",
    "sqe_uniform": "C: squared-distance channel cost, offset + uniform stretch (2x2 completion)",
    "single_A_narrow": "A, stretch 0.85-1.15",
    "single_A_rigid": "A, stretch fixed at 1",
    "single_A_clip": "A, positions clipped to the trace (DTW end convention)",
}
MAIN = ["histology", "ephys_only", "single_A", "single_B", "single_A_prior", "single_A_prior_Tval", "sqe_uniform"]
SENS = ["single_A", "single_A_narrow", "single_A_rigid", "single_A_clip"]
# (variant, reference): each variant vs the two published methods, then the 2x2 contrasts
# (B vs A: warping with the Student-t likelihood; C vs histology: warping with the squared distance;
# A vs C and B vs histology: likelihood at fixed warping), then the sensitivity variants.
PAIRS = [
    (v, r) for v in ("single_A", "single_B", "single_A_prior", "single_A_prior_Tval", "sqe_uniform")
    for r in ("histology", "ephys_only")
] + [
    ("single_B", "single_A"), ("histology", "sqe_uniform"), ("sqe_uniform", "single_A"),
    ("single_A_prior", "single_A"),
    ("single_A_narrow", "histology"), ("single_A_rigid", "histology"),
]
METRICS = [("cosmos_acc", "Cosmos acc."), ("beryl_acc", "Beryl acc."), ("median_distance_um", "Distance (um)")]
CONF_METRICS = [
    ("high_conf_fraction", "High-conf. fraction"),
    ("cosmos_acc_high_conf", "Cosmos acc. (high conf.)"),
    ("beryl_acc_high_conf", "Beryl acc. (high conf.)"),
    ("median_distance_um_high_conf", "Distance (high conf.)"),
]


def to_md(df: pd.DataFrame) -> str:
    """A pipe table (no tabulate dependency)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.to_numpy()) + " |")
    return chr(10).join(lines)


def fmt(x, metric):
    q1, q2, q3 = np.nanpercentile(x, [25, 50, 75])
    if "distance" in metric:
        return f"{q2:.0f} [{q1:.0f}, {q3:.0f}]"
    return f"{q2:.3f} [{q1:.3f}, {q3:.3f}]"


def main():
    h = pd.read_csv(HELDOUT)
    h["seconds_total"] = h["seconds"]
    s = pd.read_csv(HERE / "single_model_metrics.csv")
    tuned = HERE / "single_model_tuned_metrics.csv"
    if tuned.exists():
        s = pd.concat([s, pd.read_csv(tuned)], ignore_index=True)
    s["seconds_total"] = s["seconds_search"] + s["seconds_confidence"].fillna(0.0)
    df = pd.concat([h, s], ignore_index=True)
    df["error"] = df["error"].fillna("").astype(str)
    ok = df[df["error"] == ""]
    md = []

    # failures
    md.append("### Failures\n")
    n_all = df.groupby("method")["pid"].nunique()
    for m in MAIN + SENS[1:]:
        bad = df[(df["method"] == m) & (df["error"] != "")]
        line = f"- {m}: {n_all.get(m, 0) - len(bad)}/{n_all.get(m, 0)} succeeded"
        if len(bad):
            line += "; failed: " + "; ".join(f"{p[:8]} ({e[:90]})" for p, e in zip(bad.pid, bad.error))
        md.append(line)
    pid_sets = [set(ok.loc[ok.method == m, "pid"]) for m in MAIN + SENS]
    common = sorted(set.intersection(*pid_sets))
    md.append(f"\nCommon set (all methods succeeded): n = {len(common)}\n")
    c = ok[ok.pid.isin(common)]
    piv = {k: c.pivot(index="pid", columns="method", values=k) for k, _ in METRICS + CONF_METRICS}

    def table(methods, metrics):
        rows = []
        for m in methods:
            r = {"method": m, "description": LABELS[m]}
            for k, name in metrics:
                r[name] = fmt(piv[k][m].to_numpy(), k)
            sec = c.loc[c.method == m, "seconds_total"]
            r["s / insertion (median)"] = f"{sec.median():.2f}"
            rows.append(r)
        return pd.DataFrame(rows)

    t_main = table(MAIN, METRICS)
    t_conf = table([m for m in MAIN], CONF_METRICS).drop(columns=["s / insertion (median)"])
    t_sens = table(SENS, METRICS)
    t_main.to_csv(HERE / "table_main.csv", index=False)
    t_sens.to_csv(HERE / "table_sensitivity.csv", index=False)
    t_conf.to_csv(HERE / "table_confidence.csv", index=False)
    md.append("### Main table: median [IQR] over the common test set\n")
    md.append(to_md(t_main.drop(columns=["description"])))
    md.append("\n### High-confidence channels (p_good >= 0.5): median [IQR]\n")
    md.append(to_md(t_conf.drop(columns=["description"])))
    md.append("\n### Sensitivity of A\n")
    md.append(to_md(t_sens.drop(columns=["description"])))

    # paired tests
    rows = []
    for v, ref in PAIRS:
        for k, name in METRICS:
            a, b = piv[k][v].to_numpy(), piv[k][ref].to_numpy()
            good = np.isfinite(a) & np.isfinite(b)
            d = a[good] - b[good]
            try:
                stat, p = wilcoxon(a[good], b[good])
            except ValueError:
                stat, p = np.nan, np.nan
            better = (d < 0) if "distance" in k else (d > 0)
            rows.append(dict(
                variant=v, reference=ref, metric=name, n=int(good.sum()),
                median_variant=float(np.median(a[good])), median_reference=float(np.median(b[good])),
                median_paired_difference=float(np.median(d)),
                fraction_variant_better=float(np.mean(better)),
                fraction_tied=float(np.mean(d == 0)),
                wilcoxon_W=float(stat), p_value=float(p),
            ))
    tests = pd.DataFrame(rows)
    tests.to_csv(HERE / "tests.csv", index=False)
    md.append("\n### Paired Wilcoxon signed-rank tests (two-sided), common set\n")
    tt = tests.copy()
    tt["p_value"] = tt["p_value"].map(lambda p: f"{p:.1e}")
    for col in ("median_variant", "median_reference", "median_paired_difference"):
        tt[col] = tt[col].round(3)
    tt["fraction_variant_better"] = tt["fraction_variant_better"].round(2)
    md.append(to_md(tt.drop(columns=["wilcoxon_W", "fraction_tied"])))

    # stretch diagnostics
    md.append("\n### Stretch chosen by the uniform-stretch variants (common set)\n")
    for m in ("single_A", "single_A_prior", "single_A_prior_Tval", "single_A_narrow", "sqe_uniform"):
        lam = c.loc[c.method == m, "stretch"].to_numpy()
        lo, hi = (0.85, 1.15) if m == "single_A_narrow" else (0.80, 1.30)
        md.append(
            f"- {m}: median {np.median(lam):.2f} [IQR {np.percentile(lam, 25):.2f}, "
            f"{np.percentile(lam, 75):.2f}]; at the lower / upper bound: "
            f"{np.mean(np.isclose(lam, lo)):.0%} / {np.mean(np.isclose(lam, hi)):.0%}"
        )
    for m in ("histology", "single_B"):
        rf = c.loc[c.method == m, "rigid_fallback"]
        md.append(f"- {m}: rigid fallback in {rf.astype(str).str.lower().eq('true').mean():.0%} of insertions")

    # prior-weight curves (validation: selection; test: shown for reference only)
    for split in ("validation", "test"):
        f = HERE / f"prior_weight_{split}.csv"
        if not f.exists():
            continue
        pw = pd.read_csv(f)
        pw = pw[pw["error"].fillna("") == ""]
        cur = pw.groupby("T").agg(
            n=("pid", "nunique"),
            mean_distance_mean=("mean_distance_um", "mean"),
            mean_distance_median=("mean_distance_um", "median"),
            cosmos_median=("cosmos_acc", "median"),
            beryl_median=("beryl_acc", "median"),
            stretch_median=("stretch", "median"),
        ).round(3)
        md.append(f"\n### Single model on the trace, score lik + T x plan prior, by T ({split})\n")
        md.append(to_md(cur.reset_index()))

    # runtime
    md.append("\n### Runtime per insertion (s, median [IQR])\n")
    for m in MAIN + SENS[1:]:
        sec = c.loc[c.method == m, "seconds_total"].to_numpy()
        extra = ""
        if m in s.method.unique():
            ss = c.loc[c.method == m, "seconds_search"].to_numpy()
            extra = f" (search {np.median(ss):.2f})"
        md.append(f"- {m}: {np.median(sec):.2f} [{np.percentile(sec, 25):.2f}, {np.percentile(sec, 75):.2f}]{extra}")
    (HERE / "tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
