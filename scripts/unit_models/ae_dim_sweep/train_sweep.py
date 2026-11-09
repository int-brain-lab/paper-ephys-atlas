"""Step 2: retrain the three modality autoencoders at several code sizes.

Every setting is the released model's (config.json of the release), except
``modality_latent_dim`` and ``seed``. Training is ``ephysatlas.unit_level_encoder.train
.train_autoencoder`` itself: AdamW, VICReg variance + covariance terms, early stopping on the
validation loss, same probe split. Each run writes runs/d<D>_seed<S>/ (checkpoint, history,
metrics.json); finished runs are skipped.

Usage: python train_sweep.py --dims 5 10 20 40 --seeds 0
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import time

import numpy as np
import torch

from common import (
    RUNS_DIR,
    SPLITS,
    load_data,
    reconstruction_metrics,
    release_config,
    best_epoch,
    train_means,
)
from ephysatlas.unit_level_encoder.data import set_seed
from ephysatlas.unit_level_encoder.train import train_autoencoder


def code_version() -> str:
    import ephysatlas

    repo = __import__("pathlib").Path(ephysatlas.__file__).resolve().parents[2]
    try:
        return subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dims", type=int, nargs="+", default=[5, 10, 20, 40])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base = release_config(device)
    data = load_data(base)
    means = train_means(data)
    ids = {k: np.flatnonzero(data.split == v) for k, v in SPLITS.items()}
    print({k: len(v) for k, v in ids.items()}, flush=True)

    for seed in args.seeds:
        for d in args.dims:
            run_dir = RUNS_DIR / f"d{d:02d}_seed{seed}"
            if (run_dir / "metrics.json").exists():
                print(f"[skip] {run_dir.name} done", flush=True)
                continue
            cfg = copy.deepcopy(base)
            cfg.modality_latent_dim = int(d)
            cfg.seed = int(seed)
            set_seed(cfg.seed)
            t0 = time.time()
            model, payload, path = train_autoencoder(data, cfg, run_dir)
            minutes = (time.time() - t0) / 60
            history = payload["history"]
            out = {
                "modality_latent_dim": int(d),
                "seed": int(seed),
                "checkpoint": str(path),
                "epochs_run": len(history),
                "best_epoch": best_epoch(history, cfg.ae_min_delta),
                "best_validation_loss": payload["best_validation_loss"],
                "train_minutes": minutes,
                "ibleatools_commit": code_version(),
                "test": reconstruction_metrics(model, data, ids["test"], means, device),
                "validation": reconstruction_metrics(
                    model, data, ids["validation"], means, device
                ),
            }
            (run_dir / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
            summary = " ".join(
                f"{m}={out['test'][m]['fve']:.4f}" for m in ("waveform", "acg", "stpc")
            )
            print(
                f"[done] {run_dir.name}: {len(history)} epochs (best {out['best_epoch']}), "
                f"{minutes:.1f} min, test FVE {summary}",
                flush=True,
            )
            del model
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
