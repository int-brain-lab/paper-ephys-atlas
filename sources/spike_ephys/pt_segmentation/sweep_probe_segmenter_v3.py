"""v3 sweep — optimize CHANNEL F1 (not neuron mIoU). Wider search.

Differences from v1:
- Objective metric = ch_f1 (was neur_miou)
- feat_dim range expanded to {32, 64, 128, 256} (was {32, 64, 128})
- ch_enc_hidden adds 'wide' preset (1024, 256)
- planes_mult adds 2.0 (was {0.5, 1.0, 1.5})
- channel_loss_weight range raised to [0.5, 5.0] (was [0.1, 2.0])
- use_target_loc frozen True (winners always had it)
- ch_enc_dropout range narrowed to [0.2, 0.55]
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import optuna

from spike_ephys.pt_segmentation.sweep_probe_segmenter import make_objective

STUDY_NAME = "probe_seg_v3_chanfocus"

_CH_HIDDEN_PRESETS_V3 = {
    "shallow": "256,32",
    "med":     "512,64",
    "deep":    "1024,128",
    "wide":    "1024,256",
}


def suggest_hparams(trial: optuna.trial.Trial) -> dict:
    return {
        "lr": trial.suggest_float("lr", 8e-5, 1e-3, log=True),
        "wd": trial.suggest_float("wd", 1e-5, 1e-2, log=True),
        "feat_dim": trial.suggest_categorical("feat_dim", [32, 64, 128, 256]),
        "share_planes": trial.suggest_categorical("share_planes", [4, 8, 16]),
        "nsample_preset": trial.suggest_categorical("nsample_preset", ["med", "large"]),
        "planes_mult": trial.suggest_categorical("planes_mult", [1.0, 1.5, 2.0]),
        "channel_loss_weight": trial.suggest_float("channel_loss_weight", 0.5, 5.0, log=True),
        "ch_enc_hidden": trial.suggest_categorical(
            "ch_enc_hidden", ["shallow", "med", "deep", "wide"]
        ),
        "ch_enc_dropout": trial.suggest_float("ch_enc_dropout", 0.2, 0.55),
        "use_target_loc": True,   # frozen — v1/v2 winners always had it
    }


# Override v1's globals so make_objective uses the v3 search space + presets.
import spike_ephys.pt_segmentation.sweep_probe_segmenter as _v1
_v1.suggest_hparams = suggest_hparams
_v1.STUDY_NAME = STUDY_NAME
_v1._CH_HIDDEN_PRESETS = _CH_HIDDEN_PRESETS_V3   # adds 'wide' preset


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--study_dir", required=True)
    p.add_argument("--n_trials", type=int, default=4)
    p.add_argument("--max_epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--nproc_per_node", type=int, default=1)
    p.add_argument("--metric", default="ch_f1",
                   choices=["neur_miou", "neur_f1", "ch_miou", "ch_f1", "combined_miou"])
    p.add_argument("--poll_interval", type=float, default=10.0)
    p.add_argument("--n_warmup_steps", type=int, default=15)
    p.add_argument("--n_startup_trials", type=int, default=6)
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
    print(f"[v3 chanfocus] sampler_seed={sampler_seed} task="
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
    print(f"\n=== v3 sweep summary (this worker) ===")
    print(f"completed: {len(completed)}  pruned: {len(pruned)}")
    if completed:
        best = study.best_trial
        print(f"best: trial {best.number}  value={best.value:.4f}  params={best.params}")


if __name__ == "__main__":
    sys.exit(main())
