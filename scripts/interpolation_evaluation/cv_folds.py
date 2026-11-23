"""Five-fold cross-validation of the channel-level model and the baselines of the channel
interpolation figure, by session.

Every insertion that passes the QC (the 956 of the release) is a test insertion in exactly
one fold; the folds group insertions by session, as the release split does. In each fold, 10% of
the other sessions are the validation set (early stopping, kernel width), the rest the training
set, and every statistic (clipping, standardisation, neighbour bank) is refitted on it. The networks
are trained with the release's architecture and settings (run_channel_model.TrainConfig, seed 0,
standard mirrored context), and predict as the release does (interpolated context, mean over four
neighbour draws). The cellular-only and molecular-only variants hide the other context, as in
interpolation_ablation.py.

Order: all folds of the full model first, then the two ablations, so the main comparison is ready
first; checkpoints and predictions are cached, so the script resumes where it stopped.

Outputs (cv/): fold<k>_split.json, fold<k>_<variant>.pt, fold<k>_test.npz (pid, y, every method's
predictions), fold<k>_val_kde.npz, scores.csv (fold, method, feature, r2).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from common import (
    FEATURE_LIST,
    EVAL_DIR,
    Bank,
    GridSmoother,
    channel_arrays,
    predict_network,
    ablation,
    session_of,
    standardise_context,
)

sys.path.insert(0, str(Path(ablation.__file__).parents[1]))
from run_channel_model import TrainConfig  # noqa: E402

from ephysatlas.spatial_encoder.model import NeighborInpaintingModel, train_hybrid  # noqa: E402
from ephysatlas.spatial_encoder.utils import (  # noqa: E402
    AtlasPCAConfig,
    ContextAtlasManager,
    LoadInsertionData,
    build_channels_plus_emptyvoxels_with_neighbors,
)
from iblatlas.atlas import AllenAtlas  # noqa: E402

# --- user-editable settings ---------------------------------------------------------------------
N_FOLDS = 5
FOLD_SEED = 2026
VAL_FRACTION = 0.1
VARIANTS = ("molecular + cellular", "molecular", "cellular")
SIGMAS_UM = (100, 150, 200, 300, 400, 500, 750, 1000, 1500)
OUT = EVAL_DIR / "cv"
# -------------------------------------------------------------------------------------------------


def fold_manifests(pid_names):
    sessions = session_of(pid_names)
    if pd.isna(sessions).any():
        raise RuntimeError("insertions without a session")
    unique = np.unique(sessions)
    rng = np.random.default_rng(FOLD_SEED)
    fold_of = dict(zip(rng.permutation(unique), np.arange(len(unique)) % N_FOLDS))
    folds = []
    for k in range(N_FOLDS):
        test_s = {s for s in unique if fold_of[s] == k}
        rest = np.array(sorted(set(unique) - test_s))
        val_s = set(rng.choice(rest, size=int(round(VAL_FRACTION * len(rest))), replace=False))
        pick = lambda keep: sorted(str(p) for p, s in zip(pid_names, sessions) if keep(s))  # noqa: E731
        folds.append({
            "train_pids": pick(lambda s: s not in test_s and s not in val_s),
            "validation_pids": pick(lambda s: s in val_s),
            "test_pids": pick(lambda s: s in test_s),
            "source": f"5-fold cross-validation by session of the 956 QC-passing insertions (seed {FOLD_SEED}), fold {k}",
        })
    return folds


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tc = TrainConfig()
    cfg = ablation.Config()
    release, _, _, _, _ = ablation._resolve_verified_release(cfg)
    device = cfg.device
    ctx_manager = ContextAtlasManager(
        AtlasPCAConfig(n_cell_pcs=tc.n_cell_pcs, n_gene_pcs=tc.n_gene_pcs),
        regenerate_context=False,
        output_dir=release.context_dir,
    )
    pid_names, ephys, positions, _ = LoadInsertionData(
        project=tc.project, agg=tc.agg, VINTAGE=cfg.vintage, path_data=cfg.data_dir,
        exclude_pids=ablation.release_excluded_pids(),
    )
    pid_names = [str(p) for p in pid_names]
    print(f"[data] {len(pid_names)} insertions", flush=True)
    folds = fold_manifests(pid_names)
    for k, manifest in enumerate(folds):
        (OUT / f"fold{k}_split.json").write_text(json.dumps(manifest, indent=1))
        print(f"[fold {k}] train {len(manifest['train_pids'])} val {len(manifest['validation_pids'])} "
              f"test {len(manifest['test_pids'])}", flush=True)
    brain_atlas = AllenAtlas()

    for variant in VARIANTS:
        for k, manifest in enumerate(folds):
            tag = variant.replace(" + ", "_and_")
            ckpt = OUT / f"fold{k}_{tag}.pt"
            test_npz = OUT / f"fold{k}_test.npz"
            done = dict(np.load(test_npz, allow_pickle=True)) if test_npz.exists() else {}
            if f"pred::{variant}" in done:
                continue
            start = time.time()
            torch.manual_seed(tc.seed)
            np.random.seed(tc.seed)
            (train_loader, conf_train_loader, val_loader, test_loader, e_mean_t, e_std_t, ctx_mean_t, ctx_std_t,
             split_info, stats) = build_channels_plus_emptyvoxels_with_neighbors(
                ctx_manager, ephys, positions, RADIUS_UM=tc.radius_um, M_MAX=tc.m_max, pid_names=pid_names,
                batch_size_train=tc.batch_size_train, batch_size_eval=tc.batch_size_eval, seed=tc.seed,
                split_manifest=manifest, return_preprocessing_stats=True,
            )
            e_mean, e_std = e_mean_t.cpu().numpy(), e_std_t.cpu().numpy()
            f_ctx, f_e = int(ctx_mean_t.numel()), int(e_mean_t.numel())
            n_cell = tc.n_cell_pcs
            keep = {"cellular": slice(0, n_cell), "molecular": slice(n_cell, f_ctx),
                    "molecular + cellular": slice(0, f_ctx)}[variant]

            base = NeighborInpaintingModel(
                f_ctx=f_ctx, f_ephys=f_e, f_out=f_e, e_mean=e_mean_t, e_std=e_std_t, ctx_mean=ctx_mean_t,
                ctx_std=ctx_std_t, d_model=tc.d_model, nhead=tc.nhead, depth=tc.depth, drop=tc.drop,
                use_positions=tc.use_positions,
            ).to(device)
            model = base if variant == "molecular + cellular" else ablation.ContextMaskedModel(base, keep).to(device)
            if ckpt.exists():
                model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["model_state"])
            else:
                optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
                model, _, best_epoch, best_value = train_hybrid(
                    model, train_loader, val_loader, optimizer, epochs=tc.epochs, device=device, lambda_sup=1.0,
                    lambda_ctr=tc.lambda_ctr, pos_radius_um=tc.pos_radius_um, patience=tc.patience,
                    checkpoint_path=None,
                )
                torch.save({"model_state": model.state_dict(), "best_epoch": best_epoch, "best_value": best_value,
                            "variant": variant, "fold": k}, ckpt)
                print(f"[fold {k} {variant}] trained: best epoch {best_epoch} in {time.time() - start:.0f} s", flush=True)

            # Test channels, as the release predicts them.
            test_xyz, test_y, test_ctx, test_pid = channel_arrays(
                test_loader, e_mean, e_std, ctx_manager, pid_names, trilinear=True
            )
            collate = train_loader.collate_fn
            bank = Bank(collate.bank_xyz, collate.bank_feat,
                        np.asarray(pid_names)[np.asarray(collate.bank_pid).astype(int)])
            ctx_std = standardise_context(test_ctx, stats["ctx_mean"], stats["ctx_std"])
            pred = predict_network(model, ctx_std, test_xyz, bank, e_mean, e_std, device)
            done.update({"pid": test_pid, "y": test_y, f"pred::{variant}": pred})

            if "pred::Region mean baseline" not in done:
                train_xyz, train_y, train_ctx, _ = channel_arrays(conf_train_loader, e_mean, e_std, ctx_manager, pid_names)
                val_xyz, val_y, _, _ = channel_arrays(val_loader, e_mean, e_std, ctx_manager, pid_names)
                done["pred::Region mean baseline"] = ablation.RegionMeanPredictor(train_xyz, train_y, brain_atlas).predict(test_xyz)
                done["pred::Region mean baseline (Beryl)"] = ablation.RegionMeanPredictor(
                    train_xyz, train_y, brain_atlas, "Beryl").predict(test_xyz)
                done["pred::Ridge regression"] = ablation.RidgePredictor(train_ctx, train_xyz, train_y, cfg.ridge_alpha).predict(test_xyz, test_ctx)
                smoother = GridSmoother(train_xyz, train_y)
                val_kde = {"y": val_y}
                for sigma in SIGMAS_UM:
                    done[f"pred::Gaussian KDE {sigma} µm"] = smoother.predict(test_xyz, sigma)
                    val_kde[f"pred::{sigma}"] = smoother.predict(val_xyz, sigma)
                np.savez_compressed(OUT / f"fold{k}_val_kde.npz", **val_kde)
            np.savez_compressed(test_npz, **done)
            r2 = ablation.r2_per_feature(test_y, pred)
            print(f"[fold {k} {variant}] test R2 {np.nanmean(r2):.4f} on {len(np.unique(test_pid))} insertions "
                  f"({time.time() - start:.0f} s)", flush=True)
            del model, base, train_loader, val_loader, test_loader, conf_train_loader
            torch.cuda.empty_cache()

    # The Beryl baseline was added after the folds were trained: for a fold that lacks it, the fold's
    # channels are rebuilt (no network) and it is computed as the Cosmos one was.
    for k, manifest in enumerate(folds):
        test_npz = OUT / f"fold{k}_test.npz"
        done = dict(np.load(test_npz, allow_pickle=True)) if test_npz.exists() else {}
        if not done or "pred::Region mean baseline (Beryl)" in done:
            continue
        (_, conf_train_loader, _, test_loader, e_mean_t, e_std_t, _, _, _, _) = build_channels_plus_emptyvoxels_with_neighbors(
            ctx_manager, ephys, positions, RADIUS_UM=tc.radius_um, M_MAX=tc.m_max, pid_names=pid_names,
            batch_size_train=tc.batch_size_train, batch_size_eval=tc.batch_size_eval, seed=tc.seed,
            split_manifest=manifest, return_preprocessing_stats=True,
        )
        e_mean, e_std = e_mean_t.cpu().numpy(), e_std_t.cpu().numpy()
        test_xyz, _, _, test_pid = channel_arrays(test_loader, e_mean, e_std, ctx_manager, pid_names, trilinear=True)
        assert np.array_equal(np.asarray(test_pid).astype(str), done["pid"].astype(str)), f"fold {k}: test channels differ"
        train_xyz, train_y, _, _ = channel_arrays(conf_train_loader, e_mean, e_std, ctx_manager, pid_names)
        cosmos = ablation.RegionMeanPredictor(train_xyz, train_y, brain_atlas).predict(test_xyz)
        # The same training channels: the rebuilt Cosmos baseline equals the saved one up to float noise.
        err = np.nanmax(np.abs(cosmos - done["pred::Region mean baseline"]) / np.nanstd(done["y"], axis=0))
        dr2 = abs(np.mean(ablation.r2_per_feature(done["y"], cosmos))
                  - np.mean(ablation.r2_per_feature(done["y"], done["pred::Region mean baseline"])))
        assert err < 1e-2 and dr2 < 1e-4, f"fold {k}: the rebuilt Cosmos baseline differs from the saved one"
        done["pred::Region mean baseline (Beryl)"] = ablation.RegionMeanPredictor(
            train_xyz, train_y, brain_atlas, "Beryl").predict(test_xyz)
        np.savez_compressed(test_npz, **done)
        print(f"[fold {k}] Beryl baseline added (rebuilt Cosmos baseline within {err:.1e} SD and {dr2:.1e} R² "
              "of the saved one)", flush=True)

    rows = []
    for k in range(N_FOLDS):
        d = dict(np.load(OUT / f"fold{k}_test.npz", allow_pickle=True))
        for key, pred in d.items():
            if key.startswith("pred::"):
                r2 = ablation.r2_per_feature(d["y"], pred)
                rows += [{"fold": k, "method": key[6:], "feature": f, "r2": float(v)} for f, v in zip(FEATURE_LIST, r2)]
    pd.DataFrame(rows).to_csv(OUT / "scores.csv", index=False)
    print(pd.DataFrame(rows).groupby(["method", "fold"]).r2.mean().unstack().round(4).to_string())


if __name__ == "__main__":
    main()
