"""Evaluate every sweep run (runs/d<D>_seed<S>/) and the released autoencoder on the TEST units.

All models are scored by the same code (common.reconstruction_metrics). Writes
runs/<run>/test_metrics.json and sweep_table.csv (one row per run and modality).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from common import (
    MODALITIES,
    OUT_DIR,
    RELEASE_DIR,
    RUNS_DIR,
    SPLITS,
    best_epoch,
    load_data,
    reconstruction_metrics,
    release_config,
    train_means,
)
from ephysatlas.unit_level_encoder.train import load_autoencoder_file


def evaluate(path, cfg, data, means, test, device):
    model, payload, _ = load_autoencoder_file(path, cfg)
    metrics = reconstruction_metrics(model, data, test, means, device)
    history = payload["history"]
    info = {
        "epochs_run": len(history),
        "best_epoch": best_epoch(history, cfg.ae_min_delta),
        "best_validation_loss": float(payload["best_validation_loss"]),
    }
    del model
    torch.cuda.empty_cache()
    return metrics, info


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = release_config(device)
    data = load_data(base)
    means = train_means(data)
    test = np.flatnonzero(data.split == SPLITS["test"])

    runs = [("release", 20, 0, RELEASE_DIR / "autoencoder.pt")]
    for run_dir in sorted(RUNS_DIR.glob("d*_seed*")):
        ckpt = sorted(run_dir.glob("ae_wave_acg_stpc_d*.pt"))
        if not ckpt:
            print(f"[skip] {run_dir.name}: no checkpoint yet")
            continue
        d, seed = run_dir.name[1:].split("_seed")
        runs.append((run_dir.name, int(d), int(seed), ckpt[0]))

    rows = []
    for name, d, seed, path in runs:
        cfg = release_config(device)
        cfg.modality_latent_dim = d
        metrics, info = evaluate(path, cfg, data, means, test, device)
        if name != "release":
            (RUNS_DIR / name / "test_metrics.json").write_text(
                json.dumps({**info, "test": metrics}, indent=2), encoding="utf-8"
            )
        for m in MODALITIES:
            t = metrics[m]
            rows.append(
                {
                    "model": name,
                    "code_size": d,
                    "seed": seed,
                    "modality": m,
                    "fve": t["fve"],
                    "fve_typical": t["fve_typical"],
                    "median_unit_r2": t["median_unit_r2"],
                    "q25_unit_r2": t["q25_unit_r2"],
                    "q75_unit_r2": t["q75_unit_r2"],
                    "frac_units_r2_gt_0.9": t["frac_units_r2_gt_0.9"],
                    "mse": t["mse"],
                    "mse_typical": t["mse_typical"],
                    "n_test_units": t["n_units"],
                    "n_atypical_units": t["n_atypical_units"],
                    **info,
                }
            )
        print(
            f"[{name}] "
            + " ".join(
                f"{m}: FVE {metrics[m]['fve']:.4f}/{metrics[m]['fve_typical']:.4f} "
                f"R2 {metrics[m]['median_unit_r2']:.4f}"
                for m in MODALITIES
            )
            + f" | epochs {info['epochs_run']} (best {info['best_epoch']})",
            flush=True,
        )
    pd.DataFrame(rows).to_csv(OUT_DIR / "sweep_table.csv", index=False)


if __name__ == "__main__":
    main()
