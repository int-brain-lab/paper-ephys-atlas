"""Paired comparison of the full model with every other method: the difference in held-out R² on
the same test channels, with 95% intervals over resamples of the test mice.

The unit of the resampling is the mouse: insertions of one mouse are not independent, and the split
is by session, so most test mice have other sessions in the training set. Every method is scored on
the same resampled channels, so the interval is that of the paired difference; one that excludes
zero is a paired test at the 5% level. The marginal interval of each method's own R² is much wider,
because it carries how hard the resampled insertions are to predict, which every method shares.

1. Release split (the 196 test insertions): all test channels; the sparsely sampled ones, with at
   most SPARSE_MAX training insertions within 500 µm (the neighbourhood the model reads); and every
   bin of DENSITY_BINS.
2. Five folds by session (cv_folds.py, cv_summary.py), pooled: each of the 956 insertions is
   predicted by the fold that held it out, so the pooled channels are independent test cases of
   five trainings; the same channel subsets, with the density counted in each fold's training set.
   Each fold alone is given as point values only: the folds share most of their training data, so
   their spread is not a variance, only a check that the ranking holds.

Run after heldout.py, density.py and cv_summary.py. Output (paired/): paired.csv, one row per split,
channel subset, method and feature group: the method's R² and interval, model minus method and
interval, the share of mice on which the model's error is lower, and the numbers of test mice,
insertions and channels.
"""
import json

import numpy as np
import pandas as pd
from common import (
    EVAL_DIR,
    GROUP_INDEX,
    GROUPS,
    RADIUS_UM,
    InsertionBootstrap,
    ablation,
    adaptive_smoothing,
    subject_of,
)
from sklearn.neighbors import KDTree

# --- user-editable settings ---------------------------------------------------------------------
N_BOOT = 10000  # as paper_numbers.py and heldout.py
SPARSE_MAX = 2  # sparsely sampled: at most this many training insertions within RADIUS_UM (the first DENSITY_BINS bin)
DENSITY_BINS = ((0, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 10_000))
MODEL = "Interpolation: molecular + cellular"
# The methods of the channel interpolation figure (panel d), the other smoothers of the interpolation
# accuracy figure, and the names of the five-fold methods (cv_summary.py) in the release's terms. In
# the folds, the single width and the adaptive rule are the ones each fold's validation insertions chose.
RELEASE_METHODS = (
    "Region mean baseline",
    "Region mean baseline (Beryl)",
    "Gaussian KDE 200 µm",
    "Gaussian KDE 500 µm",
    "Smoothing: one width chosen on validation (300 µm)",
    "Smoothing: one width per feature, chosen on validation",
    "Smoothing: multi-scale combination, fitted on validation",
    "Smoothing: best width per feature on the test set (oracle)",
    "Smoothing: adaptive width, chosen on validation",
    "Ridge regression",
    "Interpolation: cellular only",
    "Interpolation: molecular only",
    MODEL,
)
FOLD_METHODS = {
    "Region mean baseline": "Region mean baseline",
    "Region mean baseline (Beryl)": "Region mean baseline (Beryl)",
    "Smoothing 200 µm": "Gaussian KDE 200 µm",
    "Smoothing 500 µm": "Gaussian KDE 500 µm",
    "Smoothing, width chosen on validation": "Smoothing: one width chosen on validation (300 µm)",
    "Smoothing, adaptive width": "Smoothing: adaptive width, chosen on validation",
    "Ridge regression": "Ridge regression",
    "cellular": "Interpolation: cellular only",
    "molecular": "Interpolation: molecular only",
    "molecular + cellular": MODEL,
}
N_FOLDS = 5
OUT = EVAL_DIR / "paired"
# -------------------------------------------------------------------------------------------------


def nearby_insertions(train_xyz, train_pid, query_xyz):
    """Number of training insertions with a channel within RADIUS_UM of each query (as density.py)."""
    codes = np.unique(np.asarray(train_pid).astype(str), return_inverse=True)[1]
    hits = KDTree(np.asarray(train_xyz, np.float64)).query_radius(np.asarray(query_xyz, np.float64), r=RADIUS_UM * 1e-6)
    return np.array([np.unique(codes[h]).size for h in hits])


def subsets(n_nearby):
    """Channel subsets: label -> boolean mask."""
    out = {"all": np.ones(len(n_nearby), bool), "sparse": n_nearby <= SPARSE_MAX}
    for lo, hi in DENSITY_BINS:
        out[f"{lo}-{hi}" if hi < 10_000 else f">={lo}"] = (n_nearby >= lo) & (n_nearby <= hi)
    return out


def mice_model_better(boot, method, features):
    """Share of mice on which the model's squared error, relative to each feature's variance on these
    channels, is lower than the method's (each mouse's contribution to the R² difference)."""
    n, s1, s2 = boot.n.sum(0), boot.s1.sum(0), boot.s2.sum(0)
    ss_tot = s2 - s1 ** 2 / n
    d = (boot.res[method] - boot.res[MODEL]) / ss_tot
    d = d.mean(1) if features is None else d[:, features].mean(1)
    return float(np.mean(d > 0))


def compare(split, y, pid, preds, n_nearby, n_boot=N_BOOT):
    """Rows of paired.csv for one split: every subset, method and feature group."""
    mice = subject_of(pid)
    rows = []
    for label, m in subsets(n_nearby).items():
        if m.sum() == 0:
            continue
        boot = InsertionBootstrap(y[m], mice[m], {k: p[m] for k, p in preds.items()}, n_boot=max(n_boot, 1))
        for method in preds:
            for g in ("all",) + GROUPS:
                f = None if g == "all" else GROUP_INDEX[g]
                r2, lo, hi = boot.summary(method, f)
                row = {"split": split, "channels": label, "method": method, "group": g, "r2": r2,
                       "r2_lo": lo, "r2_hi": hi, "model_minus_method": np.nan, "diff_lo": np.nan, "diff_hi": np.nan,
                       "mice_model_better": np.nan, "mice": len(np.unique(mice[m])),
                       "insertions": len(np.unique(pid[m])), "test_channels": int(m.sum())}
                if method != MODEL:
                    d, dlo, dhi = boot.summary(MODEL, f, versus=method)
                    row.update(model_minus_method=d, diff_lo=dlo, diff_hi=dhi,
                               mice_model_better=mice_model_better(boot, method, f))
                if n_boot == 0:
                    row.update(r2_lo=np.nan, r2_hi=np.nan, diff_lo=np.nan, diff_hi=np.nan)
                rows.append(row)
    return rows


def release_rows():
    a = np.load(EVAL_DIR / "heldout" / "arrays.npz", allow_pickle=True)
    preds = np.load(EVAL_DIR / "heldout" / "predictions.npz")
    n_nearby = np.load(EVAL_DIR / "density" / "counts.npz")["n_insertions"]
    y, pid = a["test_y"], a["test_pid"].astype(str)
    assert len(n_nearby) == len(y), "density/counts.npz is not of these test channels: rerun density.py"
    print(f"[release] {len(np.unique(pid))} test insertions, {len(np.unique(subject_of(pid)))} mice, "
          f"{len(y):,} channels; sparse (<= {SPARSE_MAX} nearby): {np.mean(n_nearby <= SPARSE_MAX):.1%}", flush=True)
    return compare("release", y, pid, {k: preds[k] for k in RELEASE_METHODS}, n_nearby)


def fold_rows():
    from cv_summary import SIGMAS_UM, fold_arrays
    from ephysatlas.spatial_encoder.utils import LoadInsertionData

    cv = EVAL_DIR / "cv"
    cfg = ablation.Config()
    pid_names, ephys, positions, _ = LoadInsertionData(project=cfg.project, agg=cfg.agg, VINTAGE=cfg.vintage,
                                                       path_data=cfg.data_dir, exclude_pids=ablation.release_excluded_pids())
    pid_names = [str(p) for p in pid_names]
    rows, Y, PID, N, P = [], [], [], [], {}
    for k in range(N_FOLDS):
        saved = dict(np.load(cv / f"fold{k}_test.npz", allow_pickle=True))
        sm = dict(np.load(cv / f"fold{k}_smoothing.npz"))
        a = fold_arrays(pid_names, ephys, positions, json.loads((cv / f"fold{k}_split.json").read_text()))
        test_xyz, _, test_pid = a["test"]
        assert np.array_equal(test_pid, saved["pid"].astype(str)), "channel order differs from cv_folds.py"
        # As cv_summary.py: the width and the adaptive rule chosen on the fold's validation insertions.
        val_r2 = {s: np.mean(ablation.r2_per_feature(sm["val_y"], sm[f"val::{s}"])) for s in SIGMAS_UM}
        best = max(val_r2, key=val_r2.get)
        fp = {m: saved[f"pred::{m}"] for m in ("Region mean baseline", "Region mean baseline (Beryl)",
                                                "Ridge regression", "cellular", "molecular", "molecular + cellular")}
        fp["Smoothing 200 µm"], fp["Smoothing 500 µm"] = sm["test::200"], sm["test::500"]
        fp["Smoothing, width chosen on validation"] = sm[f"test::{best}"]
        fp["Smoothing, adaptive width"] = adaptive_smoothing(
            a["train"][0], a["validation"][0], sm["val_y"], {s: sm[f"val::{s}"] for s in SIGMAS_UM},
            test_xyz, {s: sm[f"test::{s}"] for s in SIGMAS_UM})[0]
        fp = {FOLD_METHODS[m]: p for m, p in fp.items()}
        n_nearby = nearby_insertions(a["train"][0], a["train"][2], test_xyz)
        y, pid = saved["y"], saved["pid"].astype(str)
        rows += compare(f"fold {k}", y, pid, fp, n_nearby, n_boot=0)
        Y.append(y), PID.append(pid), N.append(n_nearby)
        for m, p in fp.items():
            P.setdefault(m, []).append(p)
        print(f"[fold {k}] {len(np.unique(pid))} test insertions; width chosen on validation {best} µm; "
              f"sparse {np.mean(n_nearby <= SPARSE_MAX):.1%}", flush=True)
    y, pid = np.concatenate(Y), np.concatenate(PID)
    print(f"[five folds pooled] {len(np.unique(pid))} insertions, {len(np.unique(subject_of(pid)))} mice, "
          f"{len(y):,} channels", flush=True)
    order = [m for m in RELEASE_METHODS if m in P]
    rows += compare("five folds pooled", y, pid, {m: np.concatenate(P[m]) for m in order}, np.concatenate(N))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = release_rows()
    pd.DataFrame(rows).to_csv(OUT / "paired.csv", index=False)  # the release part first, the folds take longer
    rows += fold_rows()
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "paired.csv", index=False)
    pd.set_option("display.width", 250)
    show = df[(df.group == "all") & df.channels.isin(["all", "sparse"]) & ~df.split.str.startswith("fold")]
    print(show[["split", "channels", "method", "r2", "model_minus_method", "diff_lo", "diff_hi", "mice_model_better",
                "mice", "test_channels"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
