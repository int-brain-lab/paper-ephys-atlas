"""Step 1: reconstruction quality of the released unit autoencoder on the held-out TEST units.

Also fits a linear reference (PCA on the TRAIN units of each modality) at the sweep's code sizes.

Writes release_metrics.json, release_unit_r2.npz and pca_reference.csv next to this script.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from common import (
    MODALITIES,
    OUT_DIR,
    RELEASE_DIR,
    SPLITS,
    load_data,
    modality_array,
    reconstruction_metrics,
    release_config,
    summarize,
    train_means,
    typical_units,
)
from ephysatlas.unit_level_encoder.train import load_autoencoder_file

# ---- settings -----------------------------------------------------------------------------------
PCA_SIZES = (5, 10, 20, 40, 60)
# -------------------------------------------------------------------------------------------------


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = release_config(device)
    data = load_data(cfg)
    counts = {k: int((data.split == v).sum()) for k, v in SPLITS.items()}
    print(f"[data] units per split: {counts}")
    means = train_means(data)

    model, payload, _ = load_autoencoder_file(RELEASE_DIR / "autoencoder.pt", cfg)
    test = np.flatnonzero(data.split == SPLITS["test"])
    val = np.flatnonzero(data.split == SPLITS["validation"])
    test_metrics, units = reconstruction_metrics(
        model, data, test, means, device, return_units=True
    )
    val_metrics = reconstruction_metrics(model, data, val, means, device)
    # The release summary quotes the MSE of basic_test, i.e. the first 4096 TEST units.
    first = reconstruction_metrics(model, data, test[:4096], means, device)
    out = {
        "autoencoder": str(RELEASE_DIR / "autoencoder.pt"),
        "modality_latent_dim": int(cfg.modality_latent_dim),
        "units_per_split": counts,
        "test": test_metrics,
        "validation": val_metrics,
        "test_first_4096_mse": {m: first[m]["mse"] for m in MODALITIES},
        "definitions": {
            "fve": "1 - sum squared error / sum squared deviation from the TRAIN per-element "
            "mean, pooled over units and elements, in the normalized input space",
            "median_unit_r2": "median over units of 1 - squared error / squared deviation from "
            "the unit's own mean (over its waveform / ACG / coupling elements)",
            "median_unit_fve_vs_train_mean": "median over units of 1 - squared error / squared "
            "deviation from the TRAIN mean",
            "fve_typical": "fve over the TEST units whose peak |coupling| is within the 99.9th "
            "percentile of the TRAIN units' peak |coupling| (data-defined, model-independent)",
        },
    }
    (OUT_DIR / "release_metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    typical = typical_units(data)[test]
    np.savez_compressed(
        OUT_DIR / "release_unit_r2.npz",
        test_index=test,
        typical=typical,
        **{
            f"{m}_{k}": units[m][k]
            for m in MODALITIES
            for k in ("err", "dev_mean", "dev_own")
        },
    )
    for m in MODALITIES:
        t = test_metrics[m]
        print(
            f"[release] {m:8s} test FVE={t['fve']:.4f} (typical {t['fve_typical']:.4f}, "
            f"{t['n_atypical_units']} atypical) median unit R2={t['median_unit_r2']:.4f} "
            f"(IQR {t['q25_unit_r2']:.3f}-{t['q75_unit_r2']:.3f}) MSE={t['mse']:.3g} "
            f"(first 4096: {first[m]['mse']:.3g})"
        )

    # Linear reference: PCA of the TRAIN units, TEST units projected on the first k components.
    train = np.flatnonzero(data.split == SPLITS["train"])
    rows = []
    for m in MODALITIES:
        x = modality_array(data, m)
        xtr = x[train].reshape(len(train), -1)
        pca = PCA(n_components=max(PCA_SIZES), svd_solver="randomized", random_state=0)
        pca.fit(xtr)
        del xtr
        xte = x[test].reshape(len(test), -1).astype(np.float64)
        centered = xte - pca.mean_
        scores = centered @ pca.components_.T
        dev_own = (xte - xte.mean(1, keepdims=True)) ** 2
        for k in PCA_SIZES:
            rec = scores[:, :k] @ pca.components_[:k]
            err = ((centered - rec) ** 2).sum(1)
            s = summarize(err, (centered**2).sum(1), dev_own.sum(1), typical)
            rows.append({"modality": m, "code_size": k, **s})
            print(
                f"[pca] {m:8s} k={k:2d} test FVE={s['fve']:.4f} (typical {s['fve_typical']:.4f}) "
                f"median unit R2={s['median_unit_r2']:.4f}"
            )
    pd.DataFrame(rows).to_csv(OUT_DIR / "pca_reference.csv", index=False)


if __name__ == "__main__":
    main()
