"""
Optuna driver for the ProbeSegmenter hyperparameter sweep.

Wraps `train_probe_segmenter.py` as a subprocess. Per-epoch metrics are
exchanged via a JSON file polled here for `trial.report` / `should_prune`.
Direction = maximize over the configured metric (default neur_miou).

Usage (intended from inside a slurm task that owns 1+ GPUs):
    python -m spike_ephys.pt_segmentation.sweep_probe_segmenter \
        --study_dir /work/.../probe_seg_sweep --n_trials 12 \
        --max_epochs 80 --patience 15 --nproc_per_node 1

Multiple workers (one per slurm-array task) can hit the same sqlite study
concurrently.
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

STUDY_NAME = "probe_seg_v1"
PT_SEG_DIR = Path(__file__).resolve().parent

# Fixed flags shared by every trial.
FIXED_FLAGS = [
    "--use_soft_labels",
    "--seed", "42",
    "--device", "cuda",
]

NPZ_DIR       = "/projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg"
SPLIT_DIR     = "/projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24"
CELL_AGG_DIR  = "/projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates"
CHANNELS_PQT  = "/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt"
FEATURES_PQT  = "/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/raw_ephys_features_denoised.pqt"

_NSAMPLE_PRESETS = {"small": "4,8,8", "med": "8,16,16", "large": "16,32,32"}
_BASE_PLANES = (32, 64, 128)
_CH_HIDDEN_PRESETS = {"shallow": "256,32", "med": "512,64", "deep": "1024,128"}


def suggest_hparams(trial: optuna.trial.Trial) -> dict:
    """Search space tuned for the run_001 overfit pattern: heavy weight decay,
    smaller LR, regularize the channel branch, and search auxiliary-loss weight."""
    return {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "wd": trial.suggest_float("wd", 1e-5, 1e-2, log=True),
        "feat_dim": trial.suggest_categorical("feat_dim", [32, 64, 128]),
        "planes_mult": trial.suggest_categorical("planes_mult", [0.5, 1.0, 1.5]),
        "nsample_preset": trial.suggest_categorical("nsample_preset", ["small", "med", "large"]),
        "share_planes": trial.suggest_categorical("share_planes", [4, 8, 16]),
        "channel_loss_weight": trial.suggest_float("channel_loss_weight", 0.1, 2.0, log=True),
        "ch_enc_hidden": trial.suggest_categorical("ch_enc_hidden", ["shallow", "med", "deep"]),
        "ch_enc_dropout": trial.suggest_float("ch_enc_dropout", 0.1, 0.5),
        "use_target_loc": trial.suggest_categorical("use_target_loc", [True, False]),
    }


def _pick_master_port() -> int:
    job  = int(os.environ.get("SLURM_JOB_ID", os.getpid()))
    task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
    return 20000 + ((job * 13 + task * 1009) % 40000)


def build_cmd(trial_dir: Path, hp: dict, max_epochs: int, patience: int,
              state_file: Path, nproc: int, master_port: int, metric: str) -> list[str]:
    nsample_str = _NSAMPLE_PRESETS[hp["nsample_preset"]]
    planes_str  = ",".join(str(int(p * hp["planes_mult"])) for p in _BASE_PLANES)
    ch_hidden_str = _CH_HIDDEN_PRESETS[hp["ch_enc_hidden"]]
    cmd = [
        "torchrun" if nproc > 1 else sys.executable,
    ]
    if nproc > 1:
        cmd += [f"--nproc_per_node={nproc}", f"--master_port={master_port}"]
    cmd += [
        "-m", "spike_ephys.pt_segmentation.train_probe_segmenter",
        "--npz_dir",     NPZ_DIR,
        "--split_dir",   SPLIT_DIR,
        "--cell_agg_dir",CELL_AGG_DIR,
        "--channels_pqt",CHANNELS_PQT,
        "--features_pqt",FEATURES_PQT,
        "--out_dir",     str(trial_dir),
        "--epochs",      str(max_epochs),
        "--patience",    str(patience),
        "--metric",      metric,
        "--lr",          f"{hp['lr']:.6e}",
        "--wd",          f"{hp['wd']:.6e}",
        "--feat_dim",    str(hp["feat_dim"]),
        "--share_planes",str(hp["share_planes"]),
        "--nsample",     nsample_str,
        "--planes",      planes_str,
        "--channel_loss_weight", f"{hp['channel_loss_weight']:.4f}",
        "--ch_enc_hidden",       ch_hidden_str,
        "--ch_enc_dropout",      f"{hp['ch_enc_dropout']:.4f}",
        "--optuna_trial_state_file", str(state_file),
        *FIXED_FLAGS,
    ]
    if hp["use_target_loc"]:
        cmd.append("--use_target_loc")
    return cmd


def make_objective(study_dir: Path, max_epochs: int, patience: int,
                   nproc: int, poll_interval: float, metric: str) -> callable:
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
        cmd = build_cmd(trial_dir, hp, max_epochs, patience, state_file,
                        nproc, master_port, metric)
        log_path = trial_dir / "subprocess.log"
        print(f"\n[trial {trial.number:03d}] hp={hp}")
        print(f"[trial {trial.number:03d}] log: {log_path}", flush=True)

        with open(log_path, "w") as logf:
            env = os.environ.copy()
            env["PYTHONPATH"] = f"{PT_SEG_DIR.parent.parent}:{env.get('PYTHONPATH','')}"
            proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                    cwd=str(PT_SEG_DIR.parent.parent), env=env)
            last_epoch = -1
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
                    if epoch <= last_epoch:
                        continue
                    last_epoch = epoch
                    metric_val = float(state[metric])
                    trial.report(metric_val, epoch)
                    if trial.should_prune():
                        print(f"[trial {trial.number:03d}] prune at epoch {epoch} "
                              f"({metric}={metric_val:.4f})", flush=True)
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
            print(f"[trial {trial.number:03d}] subprocess exit {rc} (see {log_path})",
                  flush=True)
            raise RuntimeError(f"train exited {rc}")

        if not state_file.exists():
            raise RuntimeError(f"Trial {trial.number} produced no state.json")
        final = json.loads(state_file.read_text())
        best_metric = float(final.get("best_metric", final[metric]))
        trial.set_user_attr("best_epoch", int(final["epoch"]))
        trial.set_user_attr("final_neur_miou", float(final["neur_miou"]))
        trial.set_user_attr("final_ch_miou", float(final["ch_miou"]))
        print(f"[trial {trial.number:03d}] DONE  best {metric}={best_metric:.4f}  "
              f"final epoch={final['epoch']}", flush=True)
        return best_metric
    return objective


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--study_dir", required=True)
    p.add_argument("--n_trials", type=int, default=12)
    p.add_argument("--max_epochs", type=int, default=80)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--nproc_per_node", type=int, default=1)
    p.add_argument("--metric", default="neur_miou",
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
    print(f"[sweep] sampler_seed={sampler_seed} (worker SLURM_ARRAY_TASK_ID="
          f"{os.environ.get('SLURM_ARRAY_TASK_ID', '?')})  metric={args.metric}", flush=True)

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
    print(f"\n=== sweep summary (this worker) ===")
    print(f"completed: {len(completed)}  pruned: {len(pruned)}")
    if completed:
        best = study.best_trial
        print(f"best: trial {best.number}  value={best.value:.4f}  params={best.params}")


if __name__ == "__main__":
    sys.exit(main())
