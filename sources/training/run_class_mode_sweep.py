"""Train one model per configuration in RUNS and compare them on a common metric.

Each configuration is (name, CLASS_MODE, MODEL_VARIANT). One run is ~1.1 h
(49 s/epoch x 80, usually early-stopped near 40).

Each runs in a SEPARATE process: both env vars are read at import time in
train_point_transformer.py and fix label2idx, the splits and the model's shape,
so two configurations cannot coexist in one interpreter.

Every run is scored on a COMMON metric — macro-F1 over the 10 real regions,
excluding root, void and void_fluid. This matters: a run's own selection metric
averages over whatever class set that mode uses, so raw numbers are NOT
comparable across configurations.

Used so far for:
  - the CLASS_MODE sweep that settled mask_metric (see CLASS_MODE in
    train_point_transformer.py)
  - the architecture ablation, pt vs mlp — the paper's run_048_arch vs
    run_048_mlp, i.e. what point-cloud spatial reasoning is worth

Usage (detached, survives an SSH drop):

    setsid nohup .venv/bin/python -u sources/training/run_class_mode_sweep.py \\
        > sweep.log 2>&1 < /dev/null &
"""

# %% imports
import json
import logging
import os
import runpy
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# %% configuration
REPO = Path(os.environ.get(
    "PT_REPO", "/home/pranavrai/Work/int-brain-lab/projects/Hans_model/paper-ephys-atlas"))
SCRIPT = REPO / "sources" / "training" / "train_point_transformer.py"
PYTHON = REPO / ".venv" / "bin" / "python"
SWEEP_DIR = Path(os.environ.get("PT_SWEEP_DIR", "/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/pt_fig4_sweep"))

# (name, CLASS_MODE, MODEL_VARIANT, USE_TARGET_LOC, SEED).
# name becomes the output subdirectory.
#
# Default: the 4 x 5 grid behind panel d of the paper's figure 4 — {PT, MLP} x
# {+target_loc, no target} x 5 seeds. Each run is ~30 min (early-stopping lands
# near epoch 30), so the grid is ~10 h. Every run writes test_predictions.npz
# with `probs` and `rows`, which is what the ensemble curve is built from.
#
# Earlier sweeps, kept for reference:
#   class mode: (("all13","all13","pt",True,42), ("mask_metric","mask_metric","pt",True,42),
#                ("drop11","drop11","pt",True,42))
#   arch only:  (("pt","mask_metric","pt",True,42), ("mlp","mask_metric","mlp",True,42))
SEEDS = (42, 43, 44, 45, 46)
RUNS = tuple(
    (f"{variant}_{'target' if target else 'notarget'}_s{seed}",
     "mask_metric", variant, target, seed)
    for variant in ("pt", "mlp")
    for target in (True, False)
    for seed in SEEDS
)

# Classes left out of the common comparison metric, for every mode.
COMPARE_EXCLUDE = ("root", "void", "void_fluid")


# %% one run
def train_one(name: str, class_mode: str, variant: str,
              target: bool, seed: int) -> Path:
    """Run training + test evaluation for one configuration, in a fresh process.

    A subprocess is not incidental: both CLASS_MODE and MODEL_VARIANT are read at
    import time and fix label2idx, the split contents and the model's shape, so
    two configurations cannot coexist in one interpreter.

    Args:
        name: output subdirectory.
        class_mode: PT_CLASS_MODE — all13 | mask_metric | drop11.
        variant: PT_MODEL_VARIANT — pt | mlp.
        target: PT_USE_TARGET_LOC — feed the planned location to the model.
        seed: PT_SEED.

    Returns:
        The output directory for this run.
    """
    out_dir = SWEEP_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Skip completed runs so the grid can be resumed after an interruption.
    if (out_dir / "test_metrics.json").exists():
        logger.info("[%s] already done — skipping", name)
        return out_dir

    env = {**os.environ, "PT_CLASS_MODE": class_mode, "PT_MODEL_VARIANT": variant,
           "PT_USE_TARGET_LOC": "1" if target else "0", "PT_SEED": str(seed),
           "PT_SAVE_DIR": str(out_dir), "PT_RUN_TRAINING": "1"}
    logger.info("[%s] starting (class_mode=%s variant=%s target=%s seed=%d) -> %s",
                name, class_mode, variant, target, seed, out_dir)
    t0 = time.time()
    with open(out_dir / "run.log", "w") as log:
        rc = subprocess.call([str(PYTHON), "-u", str(SCRIPT)],
                             stdout=log, stderr=subprocess.STDOUT, env=env)
    logger.info("[%s] finished in %.1f min (exit %d)", name,
                (time.time() - t0) / 60, rc)
    if rc != 0:
        logger.error("[%s] FAILED — see %s", name, out_dir / "run.log")
    return out_dir


# %% common metric
def common_macro_f1(out_dir: Path) -> tuple[float, dict]:
    """Macro-F1 over the 10 real regions, recomputed from a run's test_metrics.

    Each mode selects on a different metric, so its own headline number is not
    comparable. Averaging per-class F1 over the same fixed class set is.

    Args:
        out_dir: a completed run directory.

    Returns:
        (macro-F1 over COMPARE_EXCLUDE's complement, the full per-class dict).
    """
    metrics = json.loads((out_dir / "test_metrics.json").read_text())
    per_class = metrics["per_class"]
    kept = {k: v for k, v in per_class.items()
            if k not in COMPARE_EXCLUDE and v["support"] > 0}
    return sum(v["f1"] for v in kept.values()) / len(kept), metrics


# %% run the sweep
if __name__ == "__main__":
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Sweep over %s -> %s", [r[0] for r in RUNS], SWEEP_DIR)

    results = {}
    for name, class_mode, variant, target, seed in RUNS:
        out_dir = train_one(name, class_mode, variant, target, seed)
        if (out_dir / "test_metrics.json").exists():
            results[name] = common_macro_f1(out_dir)
        else:
            logger.error("[%s] no test_metrics.json — skipping in comparison", name)

    # %% comparison table
    logger.info("=" * 78)
    logger.info("%-13s %10s %10s %10s %10s", "mode", "commonF1", "acc", "mIoU", "own_sel")
    logger.info("-" * 78)
    for mode, (common, metrics) in results.items():
        o = metrics["overall"]
        logger.info("%-13s %10.4f %10.4f %10.4f %10.4f", mode, common,
                    o["acc"], o["miou"], o["macro_f1_no_root"])
    logger.info("=" * 78)
    logger.info("commonF1 = macro-F1 over the 10 real regions (excludes %s) — "
                "the only column comparable ACROSS modes.", ", ".join(COMPARE_EXCLUDE))

    if results:
        best = max(results, key=lambda m: results[m][0])
        logger.info("Best on the common metric: %s (%.4f)", best, results[best][0])
        (SWEEP_DIR / "comparison.json").write_text(json.dumps(
            {m: {"common_macro_f1": c, "overall": mt["overall"],
                 "per_class": mt["per_class"], "best_epoch": mt["best_epoch"]}
             for m, (c, mt) in results.items()}, indent=2))
        logger.info("Wrote %s", SWEEP_DIR / "comparison.json")
