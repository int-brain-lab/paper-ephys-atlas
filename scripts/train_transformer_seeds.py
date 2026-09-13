"""
Train the channel Transformer region classifier once per seed.

Replaces the long ``python -m spike_ephys.classifier.cli ...`` command line with a
checked-in recipe: every hyperparameter lives in the CAPITAL block below, and the
script runs one ``Predictor(...).fit()`` per entry of ``SEEDS``.

Each run gets its own output directory, ``SAVE_DIR/SEED<index>`` numbered by the
seed's position in ``SEEDS`` (``SEED00``, ``SEED01``, ...), so repeated seeds never
overwrite each other's checkpoints.

A fresh ``Predictor`` is built per seed on purpose: ``Predictor.__init__`` reads
``seed`` and ``save_dir`` at construction time and immediately ``mkdir``s the
output directory (predictor.py:51, :56-57), and bakes ``self.seed`` into
``torch.manual_seed`` / ``random_state`` throughout ``fit()``. There is no setter,
so a single instance cannot be re-pointed between runs. The cost is that the
features table is re-read from disk once per seed (predictor.py:185).

Outputs (in each SAVE_DIR/SEED<index>):
    best_model.pt, ephysatlas_model.json, feature_scaler.npz,
    <mapping>_predictions_*.pqt, <mapping>_confusion_matrix_*.png,
    training_curves.png, training_history.npz

Usage:
    python scripts/train_transformer_seeds.py

Equivalent to running, once per seed with a per-seed --save_dir:
    python -m spike_ephys.classifier.cli \\
        --save_dir SAVE_DIR/SEED00 --split_dir SPLIT_DIR \\
        --data_version 2026_W37 --mapping Cosmos --nn_epochs 200 --seed 42 \\
        --use_preset_split --reweight --no-filter_data \\
        --model_type transformer --d_model 128 --n_heads 4 \\
        --n_transformer_layers 4 --nn_patience 20 --nn_lr 1e-4 \\
        --nn_weight_decay 1e-4 --probe_batch_size 8 --no-add_target
"""

# %% imports
import logging
from pathlib import Path

from spike_ephys.classifier.predictor import Predictor

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

# %% configuration -- edit here, nothing else
SAVE_DIR = Path("/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/outputs")
SPLIT_DIR = Path("/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/splits_dir")

# One training run per seed; index in this list names the output subdirectory.
SEEDS = [42, 43, 44, 45, 46]

# Every key Predictor reads, except `seed` and `save_dir`, which vary per run.
# Values not set by the original command line are left at their cli.py defaults so
# the two entry points train the identical model.
HPARAMS = {
    # -- data and split ----------------------------------------------------
    "data_version": "2026_W37",
    "mapping": "Cosmos",
    "use_preset_split": True,          # train/val/test from SPLIT_DIR, not CV folds
    "split_dir": str(SPLIT_DIR),
    "n_folds": 5,                      # unused while use_preset_split is True
    "filter_data": False,
    "probe_geom": "NP1",
    "drop_feature": None,              # LOFO ablation: name a feature to drop
    # -- label / feature construction --------------------------------------
    "add_target": False,               # no target-location feature
    "add_depth": False,
    "use_soft_labels": False,
    "tilt_correction": False,
    "laterality_correct": False,
    "laterality_copy": False,
    # -- class balancing (oversample and reweight are mutually exclusive) ---
    "reweight": True,
    "oversample": False,
    # -- synthetic data augmentation ---------------------------------------
    "add_synthetic_data": False,
    "n_synthetic_probes": 5000,
    # -- model choice ------------------------------------------------------
    "model_type": "transformer",       # "xgboost" | "nn" | "transformer"
    # -- transformer architecture ------------------------------------------
    "d_model": 128,
    "n_heads": 4,
    "n_transformer_layers": 4,
    "dropout": 0.3,
    "hidden_dims": [512, 256, 128],    # MLP only, ignored by the transformer
    # -- optimisation ------------------------------------------------------
    "nn_lr": 1e-4,
    "nn_epochs": 200,
    "nn_patience": 20,                 # early-stopping patience on val
    "nn_weight_decay": 1e-4,
    "nn_batch_size": 512,              # MLP only; transformer batches by probe
    "probe_batch_size": 8,             # probes per batch (transformer)
    "temperature": 1.0,                # >1 softens the output softmax
    # -- auxiliary losses (0 = disabled) -----------------------------------
    "hierarchy_weight": 0.0,
    "coarse_mapping": "Cosmos",
    "merfish_weight": 0.0,
    "merfish_level": "class",          # "class" | "subclass" | "neurotransmitter"
    "merfish_only": False,
    "no_ct_weighting": False,
    # -- Optuna hyperparameter search --------------------------------------
    "tune_hyperparams": False,
    "n_optuna_trials": 50,
    # -- XGBoost (None = XGBClassifier default), unused for the transformer -
    "xgb_max_depth": None,
    "xgb_learning_rate": None,
    "xgb_subsample": None,
    "xgb_colsample_bytree": None,
    "xgb_n_estimators": None,
    # -- greedy_parcellation mapping only ----------------------------------
    "parcellation_path": "/projects/bdeu/hyu12/data/soft_boundaries/probe_localizer_greedy/parcellation_f1_0_6.json",
    "threshold": 0.6,
}


# %% per-run hparams
def hparams_for_seed(index: int, seed: int) -> dict:
    """Build the Predictor hparams for one run of the seed sweep.

    Args:
        index: position of the seed in ``SEEDS``; names the output subdirectory.
        seed: the random seed itself, passed through to Predictor.

    Returns:
        A copy of ``HPARAMS`` with ``seed`` set and ``save_dir`` pointed at
        ``SAVE_DIR/SEED<index>`` (zero-padded to two digits, e.g. ``SEED00``).
    """
    return {
        **HPARAMS,
        "seed": seed,
        "save_dir": str(SAVE_DIR / f"SEED{index:02d}"),
    }


# %% run the sweep
if __name__ == "__main__":
    for index, seed in enumerate(SEEDS):
        hparams = hparams_for_seed(index, seed)
        logger.info(
            "Run %d/%d: seed=%d -> %s",
            index + 1, len(SEEDS), seed, hparams["save_dir"],
        )
        # No try/except: a failing seed aborts the sweep with its real traceback
        # rather than silently leaving a gap in the results.
        Predictor(hparams).fit()
    logger.info("Finished %d run(s) under %s", len(SEEDS), SAVE_DIR)
