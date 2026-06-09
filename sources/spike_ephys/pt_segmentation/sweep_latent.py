"""
Optuna driver for the LATENT pt_segmentation hyperparameter sweep.

Mirrors sweep.py but:
  - feeds precomputed stage-1 latents (wvf_encoder=latent, acg_encoder=latent)
    via --latent_npz, in place of raw wvf+acg
  - fixes the Point Transformer decoder hparams at trial_024's best
    (share_planes=4, nsample=8,16,16, planes=48,96,192)
  - tunes only LATENT-side knobs: lr, wd, feat_dim, latent_hidden, latent_dropout

Per-trial wraps train.py via torchrun, polls state.json for per-epoch metrics,
reports to Optuna for MedianPruner. Direction = maximize macro_f1_no_root.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import optuna

STUDY_NAME = "pt_seg_latent_wvf_acg_stpc_targetloc"
PT_SEG_DIR = Path(__file__).resolve().parent
TRAIN_PY = PT_SEG_DIR / "train.py"

# Fixed flags: feature_type=all + exclude_stlfp (wvf+acg+stPC), target_loc,
# soft labels, latent encoders for wvf+acg, PT decoder fixed at trial_024's best.
FIXED_FLAGS = [
    "--feature_type", "all",
    "--exclude_stlfp",
    "--use_target_loc",
    "--normalize_loc",
    "--use_soft_labels",
    "--metric", "macro_f1_no_root",
    "--seed", "42",
    "--device", "cuda",
    # Latent path
    "--wvf_encoder", "latent",
    "--acg_encoder", "latent",
    "--wvf_latent_dim", "64",
    "--acg_latent_dim", "64",
    # PT decoder fixed at trial_024 (carried over from run_048_arch refit)
    "--share_planes", "4",
    "--nsample", "8,16,16",
    "--planes", "48,96,192",
]
NPZ_DIR      = "/projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg"
SPLIT_DIR    = "/projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24"
CELL_AGG_DIR = "/projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates"
CHANNELS_PQT = "/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt"
LATENT_NPZ   = "/projects/bdeu/hyu12/data/ephys-atlas/alon_latents/all_pids_with_stage1_latents.npz"


def suggest_hparams(trial: optuna.trial.Trial) -> dict:
    """5-dim latent search: optim (lr, wd) + LatentEncoder (hidden, dropout) +
    fusion feat_dim. PT decoder hparams fixed at trial_024."""
    return {
        "lr": trial.suggest_float("lr", 3e-4, 3e-3, log=True),
        "wd": trial.suggest_float("wd", 1e-5, 1e-2, log=True),
        "feat_dim": trial.suggest_categorical("feat_dim", [16, 32, 64, 128]),
        "latent_hidden": trial.suggest_categorical("latent_hidden", [32, 64, 128, 256, 512]),
        "latent_dropout": trial.suggest_categorical("latent_dropout", [0.0, 0.1, 0.2, 0.3]),
    }


def _pick_master_port() -> int:
    job  = int(os.environ.get("SLURM_JOB_ID", os.getpid()))
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    return 20000 + ((job * 13 + task * 1009) % 40000)


def build_cmd(trial_dir: Path, hp: dict, max_epochs: int, patience: int,
              state_file: Path, nproc: int, master_port: int) -> list[str]:
    return [
        "torchrun",
        f"--nproc_per_node={nproc}",
        f"--master_port={master_port}",
        str(TRAIN_PY),
        "--npz_dir",        NPZ_DIR,
        "--out_dir",        str(trial_dir),
        "--split_dir",      SPLIT_DIR,
        "--cell_agg_dir",   CELL_AGG_DIR,
        "--channels_pqt",   CHANNELS_PQT,
        "--latent_npz",     LATENT_NPZ,
        "--epochs",         str(max_epochs),
        "--patience",       str(patience),
        "--lr",             f"{hp['lr']:.6e}",
        "--wd",             f"{hp['wd']:.6e}",
        "--feat_dim",       str(hp["feat_dim"]),
        "--latent_hidden",  str(hp["latent_hidden"]),
        "--latent_dropout", f"{hp['latent_dropout']:.4f}",
        "--optuna_trial_state_file", str(state_file),
        *FIXED_FLAGS,
    ]


def make_objective(study_dir: Path, max_epochs: int, patience: int,
                   nproc: int, poll_interval: float) -> callable:
    def objective(trial: optuna.trial.Trial) -> float:
        hp = suggest_hparams(trial)
        trial_dir = study_dir / f"trial_{trial.number:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        state_file = trial_dir / "state.json"
        prune_file = state_file.with_suffix(state_file.suffix + ".prune")
        for p in (state_file, prune_file):
            if p.exists():
                p.unlink()

        master_port = _pick_master_port()
        cmd = build_cmd(trial_dir, hp, max_epochs, patience, state_file, nproc, master_port)
        log_path = trial_dir / "subprocess.log"
        print(f"\n[trial {trial.number:03d}] hp={hp}")
        print(f"[trial {trial.number:03d}] cmd: {' '.join(cmd)}")
        print(f"[trial {trial.number:03d}] log: {log_path}", flush=True)

        with open(log_path, "w") as logf:
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                    cwd=str(PT_SEG_DIR), env=os.environ.copy())

            last_epoch_reported = -1
            try:
                while proc.poll() is None:
                    time.sleep(poll_interval)
                    if not state_file.exists():
                        continue
                    try:
                        state = json.loads(state_file.read_text())
                    except (json.JSONDecodeError, FileNotFoundError):
                        continue
                    epoch = int(state.get("epoch", 0))
                    if epoch <= last_epoch_reported:
                        continue
                    last_epoch_reported = epoch
                    metric_val = float(state["macro_f1_no_root"])
                    trial.report(metric_val, epoch)
                    if trial.should_prune():
                        print(f"[trial {trial.number:03d}] pruning at epoch {epoch} "
                              f"(macro_f1_no_root={metric_val:.4f})", flush=True)
                        prune_file.write_text("prune")
                        try:
                            proc.wait(timeout=1800)
                        except subprocess.TimeoutExpired:
                            proc.terminate()
                            proc.wait(timeout=60)
                        raise optuna.TrialPruned()
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=120)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

        rc = proc.returncode
        if rc == 42:
            raise optuna.TrialPruned()
        if rc != 0:
            print(f"[trial {trial.number:03d}] subprocess failed with code {rc} "
                  f"(see {log_path})", flush=True)
            raise RuntimeError(f"train.py exited {rc}")

        if not state_file.exists():
            raise RuntimeError(f"Trial {trial.number} produced no state.json")
        final = json.loads(state_file.read_text())
        best_metric = float(final.get("best_metric", final["macro_f1_no_root"]))
        trial.set_user_attr("best_epoch", int(final["epoch"]))
        trial.set_user_attr("final_miou", float(final["miou"]))
        trial.set_user_attr("final_macro_f1", float(final["macro_f1"]))
        print(f"[trial {trial.number:03d}] DONE  best macro_f1_no_root={best_metric:.4f}  "
              f"final epoch={final['epoch']}", flush=True)
        return best_metric

    return objective


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--study_dir", required=True,
                   help="Directory holding study.db and trial_NNN/ subdirs.")
    p.add_argument("--n_trials", type=int, default=5,
                   help="Number of trials this worker will run before exiting.")
    p.add_argument("--max_epochs", type=int, default=80,
                   help="Per-trial max epochs (cap; early-stop usually fires sooner).")
    p.add_argument("--patience", type=int, default=15,
                   help="Early-stop patience on macro_f1_no_root.")
    p.add_argument("--nproc_per_node", type=int, default=1,
                   help="GPUs per trial (passed to torchrun).")
    p.add_argument("--poll_interval", type=float, default=10.0,
                   help="Seconds between state.json polls.")
    p.add_argument("--n_warmup_steps", type=int, default=20,
                   help="MedianPruner: epochs before pruning is allowed.")
    p.add_argument("--n_startup_trials", type=int, default=8,
                   help="MedianPruner: trials before pruning is allowed.")
    p.add_argument("--sampler_seed", type=int, default=None,
                   help="TPESampler seed. None ⇒ derive per-worker from "
                        "SLURM_ARRAY_TASK_ID + SLURM_JOB_ID.")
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
    print(f"[sweep_latent] sampler_seed={sampler_seed} (worker SLURM_ARRAY_TASK_ID="
          f"{os.environ.get('SLURM_ARRAY_TASK_ID', '?')})", flush=True)

    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=storage,
        direction="maximize",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=sampler_seed),
        pruner=optuna.pruners.MedianPruner(
            n_warmup_steps=args.n_warmup_steps,
            n_startup_trials=args.n_startup_trials,
        ),
    )
    objective = make_objective(study_dir, args.max_epochs, args.patience,
                               args.nproc_per_node, args.poll_interval)
    study.optimize(objective, n_trials=args.n_trials,
                   show_progress_bar=False, gc_after_trial=True)

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    pruned    = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
    print(f"\n=== sweep_latent summary (this worker) ===")
    print(f"completed: {len(completed)}  pruned: {len(pruned)}")
    if completed:
        best = study.best_trial
        print(f"best: trial {best.number}  value={best.value:.4f}  params={best.params}")


if __name__ == "__main__":
    sys.exit(main())
