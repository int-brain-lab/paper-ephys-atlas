"""Held-out analyses of the channel-level release on its own split (663 / 97 / 196 insertions).

1. Every method of the channel interpolation figure (panel d) on the 196 test insertions, per
   channel, as interpolation_ablation.py scores them.
2. Gaussian spatial smoothing over a range of kernel widths, and the best spatial smoother that
   the validation insertions can choose: one width, one width per feature, or a non-negative
   combination of all widths per feature (multi-scale). The width that is best on the TEST set per
   feature is reported too, as an optimistic bound of the family.
3. The replicability ceiling: training channels of OTHER mice within a small radius of a test
   channel record what any position-only predictor can at best know there. Half the mean squared
   difference between the two is the variance that position cannot explain, so
   ceiling R2 = 1 - (half mean squared difference) / variance, on the test channels that have such a
   partner; the mean of the partners ("lookup") is the direct version, which counts their noise twice.
4. 95% intervals by resampling test insertions (and sessions), for each method and for the
   differences between methods.

Outputs (heldout/): arrays.npz (test, validation and training channels), predictions.npz,
scores.csv, smoothing.csv, ceiling.csv, bootstrap.csv, variogram.csv.
"""
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.linear_model import LinearRegression

from common import (
    FEATURE_LIST,
    GROUP_INDEX,
    GROUPS,
    EVAL_DIR,
    GridSmoother,
    InsertionBootstrap,
    adaptive_smoothing,
    channel_arrays,
    group_scores,
    ablation,
    session_of,
    subject_of,
)
from ephysatlas.spatial_encoder.utils import (
    AtlasPCAConfig,
    ContextAtlasManager,
    LoadInsertionData,
    build_channels_plus_emptyvoxels_with_neighbors,
)
from iblatlas.atlas import AllenAtlas

# --- user-editable settings ---------------------------------------------------------------------
SIGMAS_UM = (25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000)
EXACT_BELOW_UM = 500  # kernel widths up to this one use the exact smoother of interpolation_ablation (3-sigma ball,
# nearest channel when the ball is empty), so they match the channel interpolation figure; wider ones
# the grid (common.py)
CEILING_RADII_UM = (25, 50, 100, 200)
PARTNER_CAP = 30
VARIOGRAM_EDGES_UM = (0, 25, 50, 100, 200, 350, 500)
N_BOOT = 10000  # as paper_numbers.py
OUT = EVAL_DIR / "heldout"
# -------------------------------------------------------------------------------------------------


def setup():
    cfg = ablation.Config()
    release, release_dir, release_config, split_manifest, stats = ablation._resolve_verified_release(cfg)
    ablation._apply_release_settings(cfg, release_config)
    cfg.release_tag = hashlib.sha1(Path(release_dir).joinpath("checksums.json").read_bytes()).hexdigest()[:12]
    cfg.use_positions = bool(release.model.use_positions)
    base = ContextAtlasManager(AtlasPCAConfig(n_cell_pcs=cfg.n_cell_pcs, n_gene_pcs=cfg.n_gene_pcs),
                               regenerate_context=False, output_dir=release.context_dir)
    bilateral = ablation.BilateralAverageContextManager(base)
    pid_names, ephys, positions, _ = LoadInsertionData(project=cfg.project, agg=cfg.agg, VINTAGE=cfg.vintage,
                                                       path_data=cfg.data_dir, exclude_pids=ablation.release_excluded_pids())
    pid_names = [str(p) for p in pid_names]
    loaders = build_channels_plus_emptyvoxels_with_neighbors(
        bilateral, ephys, positions, RADIUS_UM=cfg.radius_um, M_MAX=cfg.m_max, pid_names=pid_names,
        batch_size_train=cfg.batch_size_train, batch_size_eval=cfg.batch_size_eval, seed=0,
        split_manifest=split_manifest,
        preprocessing_stats={k: v for k, v in stats.items() if k not in {"ctx_mean", "ctx_std"}},
    )
    return cfg, release, base, bilateral, pid_names, loaders


def neural_predictions(cfg, release, bilateral, loaders, test_xyz):
    train_loader, _, val_loader, _, e_mean_t, e_std_t, ctx_mean, ctx_std, _ = loaders
    e_mean, e_std = e_mean_t.cpu().numpy(), e_std_t.cpu().numpy()
    f_ctx, f_e, n_cell = int(ctx_mean.numel()), int(e_mean_t.numel()), cfg.n_cell_pcs
    out = {"Interpolation: molecular + cellular": release.wrapper.predict_xyz(test_xyz)}
    for method, name, keep in (
        ("Interpolation: cellular only", "merfish_only_bilateral", slice(0, n_cell)),
        ("Interpolation: molecular only", "agea_only_bilateral", slice(n_cell, f_ctx)),
    ):
        model = ablation.train_or_load_ablation_model(
            cfg, name=name, keep_slice=keep, train_loader=train_loader, val_loader=val_loader, f_ctx=f_ctx,
            f_e=f_e, e_mean_t=e_mean_t, e_std_t=e_std_t, ctx_mean=ctx_mean, ctx_std=ctx_std, enabled=False,
        )
        out[method] = ablation.predict_as_released(model, release.wrapper, bilateral, test_xyz, e_mean, e_std,
                                             ctx_mean.cpu().numpy(), ctx_std.cpu().numpy(), cfg.device)
    return out


def smoothing(train_xyz, train_y, query_xyz, tag):
    grid = GridSmoother(train_xyz, train_y)
    cache = OUT / "smoothing_cache"
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for sigma in SIGMAS_UM:
        exact = sigma <= EXACT_BELOW_UM
        path = cache / f"{tag}_{sigma}um_{'exact' if exact else 'grid'}.npy"
        if path.exists():
            out[sigma] = np.load(path)
            continue
        t = time.time()
        out[sigma] = (ablation.GaussianKDEPredictor(train_xyz, train_y, sigma).predict(query_xyz) if exact
                      else grid.predict(query_xyz, sigma)).astype(np.float32)
        np.save(path, out[sigma])
        print(f"  sigma {sigma} um ({'exact' if exact else 'grid'}): {time.time() - t:.0f} s", flush=True)
    return out


def best_smoothers(val_y, val_kde, test_y, test_kde):
    """Test predictions of the smoothers the validation set chooses, and the test oracle."""
    sigmas = list(val_kde)
    val_r2 = np.stack([ablation.r2_per_feature(val_y, val_kde[s]) for s in sigmas])  # [S, F]
    test_r2 = np.stack([ablation.r2_per_feature(test_y, test_kde[s]) for s in sigmas])
    one = sigmas[int(np.argmax(val_r2.mean(1)))]
    per_feature = np.array([sigmas[i] for i in np.argmax(val_r2, axis=0)])
    oracle = np.array([sigmas[i] for i in np.argmax(test_r2, axis=0)])
    pick = lambda chosen: np.stack([test_kde[s][:, j] for j, s in enumerate(chosen)], axis=1)  # noqa: E731
    stack = np.empty_like(test_y, dtype=np.float32)
    weights = {}
    for j in range(test_y.shape[1]):
        X = np.stack([val_kde[s][:, j] for s in sigmas], axis=1)
        ok = np.isfinite(val_y[:, j]) & np.isfinite(X).all(1)
        reg = LinearRegression(positive=True).fit(X[ok], val_y[ok, j])
        stack[:, j] = reg.predict(np.stack([test_kde[s][:, j] for s in sigmas], axis=1))
        weights[FEATURE_LIST[j]] = dict(zip(sigmas, reg.coef_.round(3)))
    preds = {
        f"Smoothing: one width chosen on validation ({one} µm)": test_kde[one],
        "Smoothing: one width per feature, chosen on validation": pick(per_feature),
        "Smoothing: multi-scale combination, fitted on validation": stack,
        "Smoothing: best width per feature on the test set (oracle)": pick(oracle),
    }
    choice = pd.DataFrame({"feature": FEATURE_LIST, "sigma_val_um": per_feature, "sigma_test_oracle_um": oracle})
    return preds, choice, weights, one


def ceiling(test_xyz, test_y, test_subj, train_xyz, train_y, train_subj, preds):
    """Ceiling R2 from training channels of other mice near each test channel (feature units)."""
    tree = cKDTree(train_xyz)
    rows, keep_masks, half_by_radius = [], {}, {}
    for radius in CEILING_RADII_UM:
        hits = tree.query_ball_point(test_xyz, radius * 1e-6)
        half = np.full(test_y.shape, np.nan, np.float64)
        look = np.full(test_y.shape, np.nan, np.float64)
        for i, h in enumerate(hits):
            h = np.asarray(h, dtype=int)
            h = h[train_subj[h] != test_subj[i]]
            if not h.size:
                continue
            d = ((train_xyz[h] - test_xyz[i]) ** 2).sum(1)
            h = h[np.argsort(d)[:PARTNER_CAP]]
            half[i] = 0.5 * np.nanmean((train_y[h] - test_y[i]) ** 2, axis=0)
            look[i] = np.nanmean(train_y[h], axis=0)
        has = np.isfinite(half).all(1)
        keep_masks[radius] = has
        half_by_radius[radius] = half
        y = test_y[has]
        var = np.nanvar(y, axis=0)
        r2_ceiling = 1 - np.nanmean(half[has], axis=0) / var
        scored = {"Ceiling (other mice, same place)": r2_ceiling,
                  "Lookup: mean of the training partners": ablation.r2_per_feature(y, look[has])}
        for m, p in preds.items():
            scored[m] = ablation.r2_per_feature(y, p[has])
        for m, r2 in scored.items():
            rows.append({"radius_um": radius, "method": m, "channels": int(has.sum()),
                         **group_scores(r2)})
        print(f"  radius {radius} um: {has.sum()} of {len(has)} test channels have a partner; ceiling "
              f"{np.mean(r2_ceiling):.3f}, model {np.mean(scored['Interpolation: molecular + cellular']):.3f}", flush=True)
    return pd.DataFrame(rows), keep_masks, half_by_radius


def variogram(test_xyz, test_y, test_subj, train_xyz, train_y, train_subj):
    """Half the mean squared difference between test and training channels of other mice, by
    distance, relative to the test variance of each feature (a cross-mouse semivariogram)."""
    tree = cKDTree(train_xyz)
    edges = np.asarray(VARIOGRAM_EDGES_UM) * 1e-6
    var = np.nanvar(test_y, axis=0)
    sums = np.zeros((len(edges) - 1, test_y.shape[1]))
    counts = np.zeros(len(edges) - 1)
    rng = np.random.default_rng(0)
    rows_ = rng.choice(len(test_xyz), size=min(20000, len(test_xyz)), replace=False)
    hits = tree.query_ball_point(test_xyz[rows_], edges[-1])
    for i, h in zip(rows_, hits):
        h = np.asarray(h, dtype=int)
        h = h[train_subj[h] != test_subj[i]]
        if not h.size:
            continue
        d = np.sqrt(((train_xyz[h] - test_xyz[i]) ** 2).sum(1))
        b = np.clip(np.digitize(d, edges) - 1, 0, len(edges) - 2)
        for k in np.unique(b):
            sel = h[b == k]
            sel = sel[:PARTNER_CAP]
            sums[k] += 0.5 * np.nanmean((train_y[sel] - test_y[i]) ** 2, axis=0)
            counts[k] += 1
    gamma = sums / counts[:, None] / var[None]
    out = []
    for k in range(len(edges) - 1):
        row = {"from_um": VARIOGRAM_EDGES_UM[k], "to_um": VARIOGRAM_EDGES_UM[k + 1], "test_channels": int(counts[k]),
               "all": float(np.mean(gamma[k]))}
        row.update({g: float(np.mean(gamma[k, GROUP_INDEX[g]])) for g in GROUPS})
        out.append(row)
    return pd.DataFrame(out)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg, release, base, bilateral, pid_names, loaders = setup()
    train_loader, conf_train_loader, val_loader, test_loader, e_mean_t, e_std_t, _, _, split_info = loaders
    e_mean, e_std = e_mean_t.cpu().numpy(), e_std_t.cpu().numpy()
    trilinear = release.wrapper.prediction_options()[0]
    test_xyz, test_y, test_ctx, test_pid = channel_arrays(test_loader, e_mean, e_std, bilateral, pid_names, trilinear=trilinear)
    val_xyz, val_y, _, val_pid = channel_arrays(val_loader, e_mean, e_std, bilateral, pid_names)
    train_xyz, train_y, train_ctx, train_pid = channel_arrays(conf_train_loader, e_mean, e_std, bilateral, pid_names)
    print(f"[data] channels: train {len(train_y)}, validation {len(val_y)}, test {len(test_y)} "
          f"({len(np.unique(test_pid))} insertions)", flush=True)
    cached = dict(np.load(OUT / "predictions.npz")) if (OUT / "predictions.npz").exists() else {}
    if cached and (OUT / "arrays.npz").exists():
        # Cached predictions are per test channel: the channels must be the ones they were made on.
        saved = np.load(OUT / "arrays.npz", allow_pickle=True)
        assert np.array_equal(saved["test_pid"].astype(str), test_pid.astype(str)) and np.allclose(
            saved["test_xyz"], test_xyz), "the test channels differ from those of predictions.npz: delete it"
    np.savez(OUT / "arrays.npz", test_xyz=test_xyz, test_y=test_y, test_pid=test_pid, val_xyz=val_xyz, val_y=val_y,
             val_pid=val_pid, train_xyz=train_xyz, train_y=train_y, train_pid=train_pid)

    neural_methods = ["Interpolation: molecular + cellular", "Interpolation: cellular only",
                      "Interpolation: molecular only"]
    base_methods = ["Region mean baseline", "Region mean baseline (Beryl)", "Ridge regression"] + neural_methods
    # Only what predictions.npz does not hold yet is computed (a baseline added later, say).
    preds = {m: cached[m] for m in base_methods if m in cached}
    if preds:
        print(f"[cache] from predictions.npz: {', '.join(preds)}", flush=True)
    for name, mapping in (("Region mean baseline", "Cosmos"), ("Region mean baseline (Beryl)", "Beryl")):
        if name not in preds:
            preds[name] = ablation.RegionMeanPredictor(train_xyz, train_y, AllenAtlas(), mapping).predict(test_xyz)
    if "Ridge regression" not in preds:
        preds["Ridge regression"] = ablation.RidgePredictor(train_ctx, train_xyz, train_y, cfg.ridge_alpha).predict(test_xyz, test_ctx)
    if not all(m in preds for m in neural_methods):
        print("[neural]", flush=True)
        preds.update(neural_predictions(cfg, release, bilateral, loaders, test_xyz))
    preds = {m: preds[m] for m in base_methods}
    print("[smoothing] test", flush=True)
    test_kde = smoothing(train_xyz, train_y, test_xyz, "test")
    print("[smoothing] validation", flush=True)
    val_kde = smoothing(train_xyz, train_y, val_xyz, "validation")
    for sigma, p in test_kde.items():
        preds[f"Gaussian KDE {sigma} µm"] = p
    best, choice, weights, one = best_smoothers(val_y, val_kde, test_y, test_kde)
    preds.update(best)
    adaptive, m_best, share, m_scores = adaptive_smoothing(train_xyz, val_xyz, val_y, val_kde, test_xyz, test_kde)
    preds["Smoothing: adaptive width, chosen on validation"] = adaptive
    print(f"[adaptive] at least {m_best} training channels within sigma (validation R2 by m: "
          + ", ".join(f"{m}: {v:.3f}" for m, v in m_scores.items()) + "); test channels per width: "
          + ", ".join(f"{k} µm {v:.0%}" for k, v in share.items() if v > 0), flush=True)
    choice.to_csv(OUT / "smoothing_choice.csv", index=False)
    pd.DataFrame(weights).T.to_csv(OUT / "smoothing_stack_weights.csv")
    np.savez(OUT / "predictions.npz", **{k: v.astype(np.float32) for k, v in preds.items()})

    scores = pd.DataFrame([{"method": m, **group_scores(ablation.r2_per_feature(test_y, p))} for m, p in preds.items()])
    scores.to_csv(OUT / "scores.csv", index=False)
    print(scores.round(4).to_string(index=False), flush=True)
    val_scores = pd.DataFrame([{"sigma_um": s, **group_scores(ablation.r2_per_feature(val_y, p))} for s, p in val_kde.items()])
    test_scores = pd.DataFrame([{"sigma_um": s, **group_scores(ablation.r2_per_feature(test_y, p))} for s, p in test_kde.items()])
    smoothing_table = val_scores.merge(test_scores, on="sigma_um", suffixes=("_val", "_test"))
    smoothing_table.to_csv(OUT / "smoothing.csv", index=False)
    print(smoothing_table.round(4).to_string(index=False), flush=True)

    print("[ceiling]", flush=True)
    test_subj, train_subj = subject_of(test_pid), subject_of(train_pid)
    keep = ["Region mean baseline", "Region mean baseline (Beryl)", "Ridge regression", "Gaussian KDE 200 µm",
            "Gaussian KDE 500 µm",
            f"Smoothing: one width chosen on validation ({one} µm)", "Smoothing: multi-scale combination, fitted on validation",
            "Smoothing: adaptive width, chosen on validation",
            "Interpolation: molecular only", "Interpolation: molecular + cellular"]
    ceil, masks, halves = ceiling(test_xyz, test_y, test_subj, train_xyz, train_y, train_subj, {m: preds[m] for m in keep})
    ceil.to_csv(OUT / "ceiling.csv", index=False)
    print(ceil.round(3).to_string(index=False), flush=True)
    np.savez(OUT / "ceiling_masks.npz", **{str(r): m for r, m in masks.items()},
             **{f"half_{r}": h.astype(np.float32) for r, h in halves.items()})
    vg = variogram(test_xyz, test_y, test_subj, train_xyz, train_y, train_subj)
    vg.to_csv(OUT / "variogram.csv", index=False)
    print(vg.round(3).to_string(index=False), flush=True)

    print("[bootstrap]", flush=True)
    rows = []
    reference = "Interpolation: molecular + cellular"
    for unit_name, units in (("insertion", test_pid), ("session", session_of(test_pid))):
        boot = InsertionBootstrap(test_y, units, preds, n_boot=N_BOOT)
        for m in preds:
            for g in ("all",) + GROUPS:
                f = None if g == "all" else GROUP_INDEX[g]
                point, lo, hi = boot.summary(m, f)
                dpoint, dlo, dhi = boot.summary(reference, f, versus=m) if m != reference else (np.nan,) * 3
                rows.append({"unit": unit_name, "method": m, "group": g, "r2": point, "lo": lo, "hi": hi,
                             "model_minus_method": dpoint, "diff_lo": dlo, "diff_hi": dhi})
    # The channels with a recording of another mouse within 50 µm, with the ceiling as a method whose
    # squared residual is half the mean squared difference to the partners.
    has = masks[50]
    sub = {m: preds[m][has] for m in keep}
    ceiling_name = "Ceiling (other mice, same place)"
    sub[ceiling_name] = test_y[has] - np.sqrt(halves[50][has])
    boot = InsertionBootstrap(test_y[has], test_pid[has], sub, n_boot=N_BOOT)
    for m in sub:
        for g in ("all",) + GROUPS:
            f = None if g == "all" else GROUP_INDEX[g]
            point, lo, hi = boot.summary(m, f)
            dpoint, dlo, dhi = boot.summary(ceiling_name, f, versus=m) if m != ceiling_name else (np.nan,) * 3
            rows.append({"unit": "insertion, partner within 50 µm", "method": m, "group": g, "r2": point, "lo": lo,
                         "hi": hi, "model_minus_method": np.nan, "diff_lo": np.nan, "diff_hi": np.nan,
                         "ceiling_minus_method": dpoint, "ceiling_diff_lo": dlo, "ceiling_diff_hi": dhi})
    pd.DataFrame(rows).to_csv(OUT / "bootstrap.csv", index=False)
    b = pd.DataFrame(rows)
    print(b[(b.unit == "insertion") & (b.group == "all")].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
