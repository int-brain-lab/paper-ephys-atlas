"""Seed-matched comparison of the anatomical contexts of the interpolation model.

interpolation_ablation.py compares the released model (molecular + cellular context, one training) with one
training each of the cellular-only and molecular-only ablations, on bilaterally averaged context.
Differences of a few thousandths of R2 between those are within the variation between trainings.
This script trains the three contexts -- cellular only, molecular only, and both -- under identical
conditions (interpolation_ablation's bilateral context, the release's split and preprocessing) for several seeds
and scores each on the held-out test insertions.

Output: FIGURES_DIR/context_ablation_seeds.csv (one row per context, seed and feature) and a printed
summary (mean and SD over seeds of the mean held-out R2, overall and per feature group). Checkpoints
are cached next to interpolation_ablation's ablations. About 10 minutes per training on a laptop GPU.
"""
import csv
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import interpolation_ablation as ablation
from ephysatlas.spatial_encoder.utils import (
    FEATURE_GROUPS,
    FEATURE_LIST,
    AtlasPCAConfig,
    ContextAtlasManager,
    LoadInsertionData,
    build_channels_plus_emptyvoxels_with_neighbors,
)

# --- user-editable settings ---------------------------------------------------------------------
SEEDS = (1, 2, 3)
CONTEXTS = ("cellular", "molecular", "molecular + cellular")
OUT_CSV = ablation.FIGURES_DIR / "context_ablation_seeds.csv"
# -------------------------------------------------------------------------------------------------


def main():
    cfg = ablation.Config()
    release, release_dir, release_config, split_manifest, stats = ablation._resolve_verified_release(cfg)
    ablation._apply_release_settings(cfg, release_config)
    cfg.release_tag = hashlib.sha1(Path(release_dir).joinpath("checksums.json").read_bytes()).hexdigest()[:12]
    cfg.use_positions = bool(ablation.load_released_combined_model(release_dir=release_dir, preprocessing_stats=stats, device=cfg.device).use_positions)

    base = ContextAtlasManager(
        AtlasPCAConfig(n_cell_pcs=cfg.n_cell_pcs, n_gene_pcs=cfg.n_gene_pcs),
        regenerate_context=False,
        output_dir=release.context_dir,
    )
    bilateral = ablation.BilateralAverageContextManager(base)
    pid_names, ephys, positions, _ = LoadInsertionData(project=cfg.project, agg=cfg.agg, VINTAGE=cfg.vintage, path_data=cfg.data_dir, exclude_pids=ablation.release_excluded_pids())
    train_loader, _, val_loader, test_loader, e_mean_t, e_std_t, ctx_mean, ctx_std, _ = build_channels_plus_emptyvoxels_with_neighbors(
        bilateral,
        ephys,
        positions,
        RADIUS_UM=cfg.radius_um,
        M_MAX=cfg.m_max,
        pid_names=[str(p) for p in pid_names],
        batch_size_train=cfg.batch_size_train,
        batch_size_eval=cfg.batch_size_eval,
        seed=0,
        split_manifest=split_manifest,
        preprocessing_stats={k: v for k, v in stats.items() if k not in {"ctx_mean", "ctx_std"}},
    )
    f_ctx, f_e, n_cell = int(ctx_mean.numel()), int(e_mean_t.numel()), cfg.n_cell_pcs
    keep = {"cellular": slice(0, n_cell), "molecular": slice(n_cell, f_ctx), "molecular + cellular": slice(0, f_ctx)}
    e_mean, e_std = e_mean_t.cpu().numpy(), e_std_t.cpu().numpy()
    test_xyz, test_y, _ = ablation.loader_arrays(test_loader, e_mean, e_std, bilateral)

    rows = []
    for seed in SEEDS:
        for context in CONTEXTS:
            cfg.seed = seed
            name = f"{context.replace(' + ', '_and_')}_bilateral_seed{seed}"
            model = ablation.train_or_load_ablation_model(
                cfg, name=name, keep_slice=keep[context], train_loader=train_loader, val_loader=val_loader,
                f_ctx=f_ctx, f_e=f_e, e_mean_t=e_mean_t, e_std_t=e_std_t, ctx_mean=ctx_mean, ctx_std=ctx_std,
            )
            pred = ablation.predict_as_released(
                model, release.wrapper, bilateral, test_xyz, e_mean, e_std,
                ctx_mean.cpu().numpy(), ctx_std.cpu().numpy(), cfg.device,
            )
            r2 = ablation.r2_per_feature(test_y, pred)
            print(f"[{context} seed {seed}] mean R2 = {np.nanmean(r2):.4f}", flush=True)
            rows += [{"context": context, "seed": seed, "feature": f, "r2": float(v)} for f, v in zip(FEATURE_LIST, r2)]
            del model
            torch.cuda.empty_cache()

    with Path(OUT_CSV).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["context", "seed", "feature", "r2"])
        w.writeheader()
        w.writerows(rows)
    df = pd.DataFrame(rows)
    group = {f: g for g, fs in FEATURE_GROUPS.items() for f in fs}
    df["group"] = df["feature"].map(group)
    per_seed = pd.concat(
        [df.groupby(["context", "seed"])["r2"].mean().rename("all")]
        + [df[df.group == g].groupby(["context", "seed"])["r2"].mean().rename(g) for g in ("lf", "ap", "waveform")],
        axis=1,
    )
    print(per_seed.groupby("context").agg(["mean", "std"]).round(4).to_string())
    print(f"-> {OUT_CSV}")


if __name__ == "__main__":
    main()
