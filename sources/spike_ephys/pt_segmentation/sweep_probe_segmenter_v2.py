"""Narrowed Optuna sweep around the v1 winner region.

v1 winners (val neur_mIoU ≥ 0.52) shared: feat_dim=32, planes_mult=1.5,
nsample=large, share_planes=16, use_target_loc=True, ch_enc_dropout ~0.47-0.49,
lr ∈ [1e-4, 4e-4], wd ∈ [3e-4, 3e-3], α ∈ [0.9, 1.2].

This driver freezes the categorical winners and re-samples around the
continuous ones with a tighter range, plus probes a couple of new dimensions
(planes_mult=2.0 to see if more capacity helps once reg is tight).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import optuna

# Reuse most of v1's machinery.
from spike_ephys.pt_segmentation.sweep_probe_segmenter import (
    make_objective,
)

STUDY_NAME = "probe_seg_v2_narrow"


def suggest_hparams(trial: optuna.trial.Trial) -> dict:
    """Tight search around the v1 winning region."""
    return {
        # Tight optim range
        "lr": trial.suggest_float("lr", 8e-5, 5e-4, log=True),
        "wd": trial.suggest_float("wd", 2e-4, 5e-3, log=True),
        # Frozen categorical winners
        "feat_dim": 32,
        "share_planes": 16,
        "nsample_preset": "large",
        "use_target_loc": True,
        # Capacity sweep: allow 1.5 (winner) and 2.0 (new, more capacity)
        "planes_mult": trial.suggest_categorical("planes_mult", [1.5, 2.0]),
        # Channel-side tightened
        "channel_loss_weight": trial.suggest_float("channel_loss_weight", 0.6, 1.5),
        "ch_enc_hidden": trial.suggest_categorical("ch_enc_hidden", ["shallow", "med"]),
        "ch_enc_dropout": trial.suggest_float("ch_enc_dropout", 0.35, 0.55),
    }


# Monkey-patch v1's suggest_hparams within make_objective.
import spike_ephys.pt_segmentation.sweep_probe_segmenter as _v1
_v1.suggest_hparams = suggest_hparams
_v1.STUDY_NAME = STUDY_NAME


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--study_dir", required=True)
    p.add_argument("--n_trials", type=int, default=4)
    p.add_argument("--max_epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--nproc_per_node", type=int, default=1)
    p.add_argument("--metric", default="neur_miou",
                   choices=["neur_miou", "neur_f1", "ch_miou", "ch_f1", "combined_miou"])
    p.add_argument("--poll_interval", type=float, default=10.0)
    p.add_argument("--n_warmup_steps", type=int, default=20)
    p.add_argument("--n_startup_trials", type=int, default=4)
    p.add_argument("--sampler_seed", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    study_dir = Path(args.study_dir)
    study_dir.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{study_dir / 'study.db'}"

    if args.sampler_seed is None:
        job  = int(os.environ.get("SLURM_JOB_ID", os.getpid()))
        task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        sampler_seed = (job * 1009 + task * 7919) & 0x7fffffff
    else:
        sampler_seed = args.sampler_seed
    print(f"[v2 narrow] sampler_seed={sampler_seed} task="
          f"{os.environ.get('SLURM_ARRAY_TASK_ID', '?')}  metric={args.metric}", flush=True)

    study = optuna.create_study(
        study_name=STUDY_NAME, storage=storage,
        direction="maximize", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=sampler_seed),
        pruner=optuna.pruners.MedianPruner(
            n_warmup_steps=args.n_warmup_steps,
            n_startup_trials=args.n_startup_trials,
        ),
    )
    objective = make_objective(study_dir, args.max_epochs, args.patience,
                               args.nproc_per_node, args.poll_interval, args.metric)
    study.optimize(objective, n_trials=args.n_trials,
                   show_progress_bar=False, gc_after_trial=True)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned    = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    print(f"\n=== v2 sweep summary (this worker) ===")
    print(f"completed: {len(completed)}  pruned: {len(pruned)}")
    if completed:
        best = study.best_trial
        print(f"best: trial {best.number}  value={best.value:.4f}  params={best.params}")


if __name__ == "__main__":
    sys.exit(main())
