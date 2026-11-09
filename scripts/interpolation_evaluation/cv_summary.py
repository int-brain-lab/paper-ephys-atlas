"""Smoothing baselines of the five folds with the smoother of the channel interpolation figure, and
the fold summary.

cv_folds.py trains the networks and scores the region and ridge baselines; its own smoothing used an
earlier grid smoother that differs from that one. Here every fold's channels are rebuilt from the
features exactly as the loaders build them (checked against the saved test values), smoothed at
each width with common.GridSmoother (which matches that smoother), and the width is chosen
on the fold's validation insertions.

Outputs (cv/): fold<k>_smoothing.npz, scores_final.csv (fold, method, feature, r2; fold "pooled" =
all 956 insertions, each predicted by the fold that held it out), summary.csv (mean R2 per fold,
method and feature group, and the differences of the full model to each method).
"""
import json

import numpy as np
import pandas as pd

from common import FEATURE_LIST, GROUP_INDEX, GROUPS, EVAL_DIR, GridSmoother, adaptive_smoothing, ablation
from ephysatlas.spatial_encoder.utils import LoadInsertionData, mirror_xyz_to_left

# --- user-editable settings ---------------------------------------------------------------------
N_FOLDS = 5
SIGMAS_UM = (100, 150, 200, 300, 400, 500, 750, 1000)
CV = EVAL_DIR / "cv"
MODEL = "molecular + cellular"
# -------------------------------------------------------------------------------------------------


def fold_arrays(pid_names, ephys, positions, manifest):
    sets = {name: set(manifest[f"{name}_pids"]) for name in ("train", "validation", "test")}
    parts = {name: ([], [], []) for name in sets}
    for p, pid in enumerate(pid_names):
        for name, members in sets.items():
            if pid in members:
                xyz = positions[p].astype(np.float32)
                valid = np.isfinite(xyz).all(1) & ~np.all(xyz == 0.0, axis=1)
                parts[name][0].append(mirror_xyz_to_left(xyz[valid]))
                parts[name][1].append(ephys[p][valid].astype(np.float32))
                parts[name][2].append(np.full(valid.sum(), pid))
    out = {name: tuple(np.concatenate(a) for a in v) for name, v in parts.items()}
    train_y = out["train"][1]
    low = np.array([np.percentile(train_y[:, j], 0.5) for j in range(train_y.shape[1])], np.float32)
    high = np.array([np.percentile(train_y[:, j], 99.5) for j in range(train_y.shape[1])], np.float32)
    return {name: (xyz, np.clip(y, low, high), pid) for name, (xyz, y, pid) in out.items()}


def main():
    cfg = ablation.Config()
    pid_names, ephys, positions, _ = LoadInsertionData(project=cfg.project, agg=cfg.agg, VINTAGE=cfg.vintage,
                                                       path_data=cfg.data_dir, exclude_pids=ablation.release_excluded_pids())
    pid_names = [str(p) for p in pid_names]
    rows, pooled = [], {}
    for k in range(N_FOLDS):
        test_npz = CV / f"fold{k}_test.npz"
        if not test_npz.exists():
            print(f"[fold {k}] not trained yet", flush=True)
            continue
        saved = dict(np.load(test_npz, allow_pickle=True))
        manifest = json.loads((CV / f"fold{k}_split.json").read_text())
        smooth_npz = CV / f"fold{k}_smoothing.npz"
        sm = dict(np.load(smooth_npz)) if smooth_npz.exists() else {}
        a = fold_arrays(pid_names, ephys, positions, manifest)
        test_xyz, test_y, test_pid = a["test"]
        assert np.array_equal(test_pid, saved["pid"].astype(str)), "channel order differs from cv_folds.py"
        err = np.nanmax(np.abs(test_y - saved["y"]) / np.nanstd(saved["y"], 0))
        assert err < 1e-3, f"test values differ from cv_folds.py ({err:.2e} SD)"
        missing = [sigma for sigma in SIGMAS_UM if f"test::{sigma}" not in sm]
        if missing:
            grid = GridSmoother(a["train"][0], a["train"][1])
            for sigma in missing:
                sm[f"test::{sigma}"] = grid.predict(test_xyz, sigma)
                sm[f"val::{sigma}"] = grid.predict(a["validation"][0], sigma)
            sm["val_y"] = a["validation"][1]
            np.savez(smooth_npz, **sm)
        val_r2 = {s_: np.mean(ablation.r2_per_feature(sm["val_y"], sm[f"val::{s_}"])) for s_ in SIGMAS_UM}
        best = max(val_r2, key=val_r2.get)
        preds = {key[6:]: v for key, v in saved.items() if key.startswith("pred::") and not key.startswith("pred::Gaussian KDE")}
        preds["Smoothing 200 µm"] = sm["test::200"]
        preds["Smoothing 500 µm"] = sm["test::500"]
        preds["Smoothing, width chosen on validation"] = sm[f"test::{best}"]
        adaptive, m_best, _, _ = adaptive_smoothing(
            a["train"][0], a["validation"][0], sm["val_y"], {s_: sm[f"val::{s_}"] for s_ in SIGMAS_UM},
            test_xyz, {s_: sm[f"test::{s_}"] for s_ in SIGMAS_UM})
        preds["Smoothing, adaptive width"] = adaptive
        print(f"[fold {k}] {len(np.unique(saved['pid']))} test insertions; width chosen on validation: {best} µm; adaptive m {m_best}; "
              + ", ".join(f"{m} {np.mean(ablation.r2_per_feature(saved['y'], p)):.3f}" for m, p in preds.items()), flush=True)
        for m, p in preds.items():
            r2 = ablation.r2_per_feature(saved["y"], p)
            rows += [{"fold": k, "method": m, "feature": f, "r2": float(v), "sigma_um": best} for f, v in zip(FEATURE_LIST, r2)]
            pooled.setdefault(m, []).append(p)
        pooled.setdefault("__y__", []).append(saved["y"])
    complete = [m for m, v in pooled.items() if m != "__y__" and len(v) == len(pooled["__y__"])]
    y = np.concatenate(pooled["__y__"])
    for m in complete:
        r2 = ablation.r2_per_feature(y, np.concatenate(pooled[m]))
        rows += [{"fold": "pooled", "method": m, "feature": f, "r2": float(v)} for f, v in zip(FEATURE_LIST, r2)]
    scores = pd.DataFrame(rows)
    scores.to_csv(CV / "scores_final.csv", index=False)

    group = {f: g for g in GROUPS for f in np.asarray(FEATURE_LIST)[GROUP_INDEX[g]]}
    scores["group"] = scores.feature.map(group)
    summary = []
    for (fold, m), d in scores.groupby(["fold", "method"]):
        row = {"fold": fold, "method": m, "all": d.r2.mean()}
        row.update({g: d[d.group == g].r2.mean() for g in GROUPS})
        summary.append(row)
    summary = pd.DataFrame(summary)
    ref = summary[summary.method == MODEL].set_index("fold")
    for g in ("all",) + GROUPS:
        summary[f"model_minus_{g}"] = summary.apply(lambda r: ref.loc[r.fold, g] - r[g] if r.fold in ref.index else np.nan, axis=1)
    summary.to_csv(CV / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summary.pivot(index="method", columns="fold", values="all").round(3).to_string())
    print(summary.pivot(index="method", columns="fold", values="model_minus_all").round(3).to_string())


if __name__ == "__main__":
    main()
