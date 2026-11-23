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
  training percentiles; averaged over the features of a group without weighting. Methods are
  compared by the paired difference in held-out R2 on the same test channels, with 95% intervals
  over resamples of the test mice (scripts/interpolation_evaluation/paired.py); sparsely sampled
  test channels have at most two training insertions within 500 um.
Each method is scored on every test insertion it can align: the histology-based alignment on all
196, the ephys-only localization and the planned trajectory on the 195 with a usable plan. Every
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
TAG = "0.0.1"  # channel- and unit-level releases (model version)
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
RETRAIN = QC_DIR / f"retrain_levels_{TAG}"  # scripts/qc_retraining
FIGURES = RESULTS_DIR / "figures"
EVAL = RESULTS_DIR / "interpolation_evaluation" / TAG  # scripts/interpolation_evaluation
UNIT_SUMMARY = RESULTS_DIR / "unit_level_model_results" / TAG / "summary.json"
DATASET_NUMBERS = RESULTS_DIR / "paper_numbers" / f"dataset_numbers_{TAG}.json"
OUT = RESULTS_DIR / "paper_numbers" / f"paper_numbers_{TAG}.json"
CHANNEL_MODEL_REPO_ID = "int-brain-lab/ea-encoder-channel"


def release_time() -> float:
    """When the channel-level release ``TAG`` was made (seconds since the epoch): the local release
    directory it was published from, when there is one, else its commit on the Hugging Face Hub.
    Without either (offline, no local release), 0: no output is treated as stale."""
    local = RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{TAG}_encoder" / "checksums.json"
    if local.exists():
        return local.stat().st_mtime
    try:
        from huggingface_hub import HfApi

        return HfApi().list_repo_commits(CHANNEL_MODEL_REPO_ID, revision=TAG)[0].created_at.timestamp()
    except Exception as err:  # offline or no such tag: report it and check nothing
        print(f"[paper_numbers] the {TAG} release time is unknown ({err}): stale outputs are not detected")
        return 0.0


# Outputs older than the channel-level release were made with an earlier release: never read.
RELEASE_TIME = release_time()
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

    # ----- QC (the QC filter figure) -----
    sys.path.insert(0, str(Path(__file__).resolve().parent / "figures"))
    from qc_filter import failed_groups

    q = pd.read_parquet(QC_DIR / "qc_levels.pqt")
    for L in ("L1", "L2", "L3", "L4", "L5"):
        put("qc", f"{L} bad", int(q[f"{L}_bad"].sum()), QC_DIR / "qc_levels.pqt", "{:,}")
        put("qc", f"{L} review", int(q[f"{L}_review"].sum()), QC_DIR / "qc_levels.pqt", "{:,}")
    groups = failed_groups(q, QC_LEVEL)
    put("qc", f"{QC_LEVEL} bad failing a test of each group (regions / elsewhere / channels)", groups.sum().to_dict(),
        QC_DIR / "qc_levels.pqt", "{}")
    unit_excluded = q[f"{QC_LEVEL}_bad"] & (q[f"{QC_LEVEL}_alignment"] | q[f"{QC_LEVEL}_ap"] | q[f"{QC_LEVEL}_waveform"])
    put("qc", f"{QC_LEVEL} bad for positions, AP or waveforms (unit-model exclusion)", int(unit_excluded.sum()),
        QC_DIR / "qc_levels.pqt", "{:,}")
    put("qc", f"{QC_LEVEL} bad for the LF band only", int((q[f"{QC_LEVEL}_bad"] & ~unit_excluded).sum()),
        QC_DIR / "qc_levels.pqt", "{:,}")

    # ----- planted problems (the QC filter figure, panel d) -----
    from qc_filter import PLANTED_TABLE, planted_rates

    planted = pd.read_parquet(PLANTED_TABLE)
    for L in ("L1", "L2", "L3", "L4", "L5"):
        for family, row in planted_rates(q, planted, L).iterrows():
            put("planted", f"{L} {family}: marked bad % [95% CI]; minus as recorded, points [95% CI] (n = {row.n:.0f})",
                f"{row.rate:.1f} [{row.lo:.1f}, {row.hi:.1f}]; {row['diff']:+.1f} [{row.diff_lo:+.1f}, {row.diff_hi:+.1f}]",
                PLANTED_TABLE, "{}")

    # ----- post hoc: the model trained without any QC, on its held-out insertions -----
    sums = np.load(RETRAIN / "sums" / "none.npz", allow_pickle=True)
    test = sums["pids"].astype(str)

    def r2(mask):
        n, s1, s2, res = (sums[k][mask] for k in ("n", "s1", "s2", "res"))
        return float(np.nanmean(1 - res.sum(axis=0) / (s2.sum(axis=0) - s1.sum(axis=0) ** 2 / n.sum())))

    al = pd.read_csv(RETRAIN / "alignment_metrics.csv")
    al = al[al["model"].eq("none") & al["error"].isna()].set_index("pid")[DISTANCE].reindex(test).to_numpy(float)
    for L in ("L1", "L2", "L3", "L4", "L5"):
        bad = q[f"{L}_bad"].reindex(test).fillna(False).to_numpy(bool)
        put("post hoc", f"no-QC model, {L}: R2 of held-out insertions pass / bad (n)",
            f"{r2(~bad):.3f} ({int((~bad).sum())}) / {r2(bad):.3f} ({int(bad.sum())})", RETRAIN / "sums" / "none.npz", "{}")
        put("post hoc", f"no-QC model, {L}: alignment distance of held-out insertions pass / bad",
            f"{med(al[~bad]):.0f} / {med(al[bad]):.0f}", RETRAIN / "alignment_metrics.csv", "{}")

    # ----- channel-level model (the channel interpolation figure, panel d, the interpolation-methods table:
    # interpolation_ablation.py) -----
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
    # ----- interpolation accuracy (the channel interpolation figure, panel d, the interpolation accuracy figure,
    # the interpolation-methods table: scripts/interpolation_evaluation) -----
    # Every method's R² and the model minus each method, paired on the same test channels, with 95%
    # intervals over resamples of the test mice (paired.py): release split and five folds pooled, on all
    # test channels and on the sparsely sampled ones; the share of mice on which the model is better.
    pairs = EVAL / "paired" / "paired.csv"
    if current(pairs):
        p = pd.read_csv(pairs)
        for (split, channels), g in p[p["split"].isin(["release", "five folds pooled"])].groupby(["split", "channels"], sort=False):
            n = g.iloc[0]
            section = f"R2, {split}, {channels} test channels ({n.test_channels:,} channels, {n.insertions} insertions, {n.mice} mice)"
            for r in g.itertuples():
                put(section, f"{r.method}: {r.group}", f"{r.r2:.3f} [{r.r2_lo:.3f}, {r.r2_hi:.3f}]", pairs, "{}")
                if pd.notna(r.model_minus_method):
                    put(section, f"model minus {r.method}: {r.group} [95% CI over mice]; share of mice the model is better",
                        f"{r.model_minus_method:+.3f} [{r.diff_lo:+.3f}, {r.diff_hi:+.3f}]; {r.mice_model_better:.0%}",
                        pairs, "{}")
        folds = p[p["split"].str.startswith("fold") & p["group"].eq("all") & p["model_minus_method"].notna()]
        for (channels, method), g in folds.groupby(["channels", "method"]):
            if channels in ("all", "sparse"):
                put("five folds, each fold (point values)", f"model minus {method}, {channels} test channels: range over folds",
                    f"{g['model_minus_method'].min():+.3f} to {g['model_minus_method'].max():+.3f}", pairs, "{}")
    boot = EVAL / "heldout" / "bootstrap.csv"
    if current(boot):
        b = pd.read_csv(boot)
        for r in b[b["unit"].eq("insertion, partner within 50 µm")].itertuples():
            gap = f"; ceiling minus method {r.ceiling_minus_method:+.3f} [{r.ceiling_diff_lo:+.3f}, {r.ceiling_diff_hi:+.3f}]" \
                if pd.notna(r.ceiling_minus_method) else ""
            put("ceiling set (another mouse within 50 um)", f"{r.method}: {r.group}", f"{r.r2:.3f}{gap}", boot, "{}")
    ceiling = EVAL / "heldout" / "ceiling.csv"
    if current(ceiling):
        c = pd.read_csv(ceiling).query("radius_um == 50")
        put("ceiling set (another mouse within 50 um)", "test channels", int(c["channels"].iloc[0]), ceiling, "{:,}")
    smoothing = EVAL / "heldout" / "smoothing.csv"
    if current(smoothing):
        s = pd.read_csv(smoothing)
        put("smoothing", "kernel width chosen on validation (um)", int(s.loc[s["all_val"].idxmax(), "sigma_um"]), smoothing, "{}")
    controlled = EVAL / "density" / "controlled.csv"
    if current(controlled):
        d = pd.read_csv(controlled)
        for k_min, g in d.groupby("k_min"):
            curves = g[g["seed"] >= 0].groupby(["method", "k"])["r2_all"].mean()
            for (method, k), v in curves.items():
                put(f"density, >= {k_min} nearby training insertions ({int(g['channels'].iloc[0]):,} channels)",
                    f"{method}: {k} kept", float(v), controlled)
            for r in g[g["seed"] < 0].itertuples():
                put(f"density, >= {k_min} nearby training insertions ({int(g['channels'].iloc[0]):,} channels)",
                    r.method, float(r.r2_ceilingset_all if r.method.startswith("Ceiling") else r.r2_all), controlled)
    observed = EVAL / "density" / "observational.csv"
    if current(observed):
        o = pd.read_csv(observed)
        for _, r in o.iterrows():
            put("density, as sampled", f"{r['method']}: {r['from']}-{r['to']} nearby insertions ({r['channels']:,} channels)",
                float(r["r2_all"]), observed)
    folds = EVAL / "cv" / "summary.csv"
    if current(folds):
        f = pd.read_csv(folds)
        per_fold, pooled = f[f["fold"].ne("pooled")], f[f["fold"].eq("pooled")].set_index("method")
        for method, g in per_fold.groupby("method"):
            put("five folds", f"{method}: R2 range over folds; pooled", f"{g['all'].min():.3f} to {g['all'].max():.3f}; "
                f"{pooled.loc[method, 'all']:.3f}", folds, "{}")
            put("five folds", f"model minus {method}: range over folds", f"{g['model_minus_all'].min():+.3f} to "
                f"{g['model_minus_all'].max():+.3f}", folds, "{}")

    # ----- histology-based alignment and ephys-only localization (the auto-alignment and ephys-only
    # localization figures) -----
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

    # ----- unit-level evidence (the unit alignment figure) -----
    if current(HELDOUT_UNIT):
        m = pd.read_csv(HELDOUT_UNIT)
        # An insertion without units keeps its channel-only alignment (as in unit_alignment.py).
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

    # ----- every insertion by QC status (the alignment QC figure) -----
    if current(DATASET):
        m = scored(DATASET, "histology")
        bad = q[f"{QC_LEVEL}_bad"].reindex(m.index).fillna(False).astype(bool)
        split = json.loads((RESULTS_DIR / "releases" / "splits" / f"split_{TAG}_all.json").read_text())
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
        from alignment_qc import load_table, relocation_groups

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
