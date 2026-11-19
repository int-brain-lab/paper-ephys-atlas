"""
Train the channel Transformer region classifier once per seed, then package the runs into a
publishable ephysatlas model directory.

Replaces the long ``python -m spike_ephys.classifier.cli ...`` command line with a checked-in
recipe: every hyperparameter lives in the CAPITAL block below, the script runs one
``Predictor(...).fit()`` per seed, and then assembles the per-seed outputs into a single release
directory that ``ephysatlas.load_pretrained`` can open. One file, one run.

The vintage, the features directory, the split and the output directory come from the command
line (``--help``). The train/val/test split is **not** drawn here: it is read from the folder
written by ``make_train_val_test_split.py``, which must be run first for the vintage.

Each run gets its own output directory, ``<out-dir>/SEED<index>`` numbered by the seed's position
in ``--seeds`` (``SEED00``, ``SEED01``, ...), so repeated seeds never overwrite each other.

A fresh ``Predictor`` is built per seed on purpose: ``Predictor.__init__`` reads ``seed`` and
``save_dir`` at construction time and immediately ``mkdir``s the output directory, and bakes
``self.seed`` into ``torch.manual_seed`` / ``random_state`` throughout ``fit()``. There is no
setter, so a single instance cannot be re-pointed between runs. The cost is that the features
table is re-read from disk once per seed.

Outputs
-------
``<out-dir>/SEED<index>/`` -- one per training run:
    best_model.pt, feature_scaler.npz, ephysatlas_model.json, config.json,
    <mapping>_predictions_*.pqt, <mapping>_confusion_matrix_*.png,
    training_curves.png, training_history.npz

``<out-dir>/ea-decoder-channel-transformer/`` -- the publishable model, written by
:func:`package_release` (the folder name becomes the manifest's ``model_id``):
    ephysatlas_model.json   root manifest, ``model_class: "ProbeTransformer"``
    checksums.json          sha1 over everything above
    SEED00/, SEED01/, ...   best_model.pt + feature_scaler.npz per seed

The release is an **ensemble**: every seed shares one architecture, feature list and label space,
so the root manifest describes them all and only the weights and scaler differ per seed.
``predict(estimator="ensemble")`` averages every seed; ``estimator="global"`` uses SEED00 alone.

Usage:
    # 1. the split, once per vintage
    python sources/training/make_train_val_test_split.py \\
        --path_features ~/data/ephys-atlas/features/ea_active/2026_W39/agg_full \\
        --out_dir sources/training/splits/2026_W39

    # 2. train the seeds and package the release
    python sources/training/train_probe_transformer.py \\
        --vintage 2026_W39 --data-dir ~/data/ephys-atlas/features
"""

# %% imports
import argparse
import json
import logging
import shutil
from pathlib import Path

from ephys_atlas.model_packaging import (
    TASK_CHANNEL_TRANSFORMER,
    check_versions,
    write_checksums,
)
from ephysatlas import model_registry
from ephysatlas.data import download_tables

# `Predictor` is imported inside __main__, not here: it pulls in xgboost *and* torch at module
# scope, and on macOS arm64 holding both runtimes in one process segfaults the moment torch does
# real tensor work. Keeping it out means package_release and hparams_for_seed can be imported --
# and tested -- without the training stack, which is the only thing that needs it.

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# %% configuration -- hyperparameters here; paths and vintage come from the command line
PROJECT = "ea_active"
# Committed split folders, one per vintage, as written by make_train_val_test_split.py.
SPLITS_ROOT = Path(__file__).resolve().parent / "splits"
# Name of the release folder inside --out-dir; package_release records it as the model_id, so it
# matches the Hugging Face repo name.
RELEASE_NAME = "ea-decoder-channel-transformer"
SPLIT_FILES = ("train.txt", "val.txt", "test.txt")

# The per-channel depth column the transformer uses as its positional signal. Recorded in the
# manifest so inference reads the same column instead of assuming a name.
POSITION_COLUMN = "axial_um"

# Default seeds (--seeds): one training run per seed; index in this list names the output subdirectory.
SEEDS = [42, 43, 44, 45, 46]

# Every key Predictor reads, except `seed`, `save_dir` and `features_dir`, which vary per run.
# Values not set by the original command line are left at their cli.py defaults so the two entry
# points train the identical model.
HPARAMS = {
    # -- data and split ----------------------------------------------------
    "data_version": None,  # set from --vintage
    "mapping": "Cosmos",
    "use_preset_split": True,  # train/val/test from --split-dir, not CV folds
    "split_dir": None,  # set from --split-dir
    "n_folds": 5,  # unused while use_preset_split is True
    "filter_data": False,
    "probe_geom": "NP1",
    "drop_feature": None,  # LOFO ablation: name a feature to drop
    # -- label / feature construction --------------------------------------
    "add_target": False,  # no target-location feature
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
    "model_type": "transformer",  # "xgboost" | "nn" | "transformer"
    # -- transformer architecture ------------------------------------------
    "d_model": 128,
    "n_heads": 4,
    "n_transformer_layers": 4,
    "dropout": 0.3,
    "hidden_dims": [512, 256, 128],  # MLP only, ignored by the transformer
    # -- optimisation ------------------------------------------------------
    "nn_lr": 1e-4,
    "nn_epochs": 200,
    "nn_patience": 20,  # early-stopping patience on val
    "nn_weight_decay": 1e-4,
    "nn_batch_size": 512,  # MLP only; transformer batches by probe
    "probe_batch_size": 8,  # probes per batch (transformer)
    "temperature": 1.0,  # >1 softens the output softmax
    # -- auxiliary losses (0 = disabled) -----------------------------------
    "hierarchy_weight": 0.0,
    "coarse_mapping": "Cosmos",
    "merfish_weight": 0.0,
    "merfish_level": "class",  # "class" | "subclass" | "neurotransmitter"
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
    "parcellation_path": None,
    "threshold": 0.6,
}


# %% data
def resolve_features_dir(
    features_root: Path, project: str, vintage: str, one=None
) -> Path:
    """Return the directory holding this vintage's feature tables, downloading it if absent.

    Keeps the path out of ``Predictor`` and off any one machine: the caller says where features
    live, and only if they are not already there is S3 touched.

    Args:
        features_root (Path): Root under which tables live as ``<project>/<vintage>/agg_full``.
        project (str): Aggregation project, e.g. ``"ea_active"``.
        vintage (str): Data version / label, e.g. ``"2026_W37"``.
        one (ONE, optional): Client used for AWS credentials when a download is needed. Built
            on demand, so a run against already-downloaded tables needs no ONE at all.

    Returns:
        Path: Directory containing ``raw_ephys_features_denoised.pqt`` and friends.
    """
    path_features = Path(features_root).joinpath(project, vintage, "agg_full")
    if path_features.joinpath("raw_ephys_features_denoised.pqt").exists():
        logger.info(f"using the feature tables already on disk at {path_features}")
        return path_features

    logger.info(f"no feature tables at {path_features}; downloading {project}/{vintage}")
    if one is None:
        # Imported here, not at module scope: a run against local tables should not need ONE.
        from one.api import ONE

        one = ONE()
    return download_tables(Path(features_root), label=vintage, project=project, one=one)


def check_split_dir(split_dir: Path) -> None:
    """Fail early unless ``split_dir`` holds the train/val/test files of a preset split.

    ``Predictor.load_preset_split`` keeps only the probes listed in these files, so a missing or
    wrong folder would not crash -- it would train on nothing, or on the wrong probes. The split
    is produced by ``make_train_val_test_split.py``, which has to be run first for the vintage.

    Args:
        split_dir (Path): Folder expected to contain ``train.txt``, ``val.txt`` and ``test.txt``.

    Raises:
        FileNotFoundError: If any of the three files is missing, naming the command to run.
    """
    missing = [name for name in SPLIT_FILES if not Path(split_dir).joinpath(name).exists()]
    if missing:
        raise FileNotFoundError(
            f"split files {missing} not found in {split_dir}. Create the split first with: "
            f"python sources/training/make_train_val_test_split.py "
            f"--path_features <data-dir>/{PROJECT}/<vintage>/agg_full --out_dir {split_dir}"
        )


# %% per-run hparams
def hparams_for_seed(
    index: int, seed: int, save_dir: Path, features_dir: Path = None, **overrides
) -> dict:
    """Build the Predictor hparams for one run of the seed sweep.

    Args:
        index (int): Position of the seed in the seed list; names the output subdirectory.
        seed (int): The random seed itself, passed through to Predictor.
        save_dir (Path): Training output root (``--out-dir``); the run writes to
            ``save_dir/SEED<index>``.
        features_dir (Path, optional): Resolved feature directory, from
            :func:`resolve_features_dir`. Predictor reads it with
            ``ephysatlas.data.read_features_from_disk``.
        **overrides: ``HPARAMS`` entries to replace for this run, e.g. ``data_version``,
            ``split_dir`` or ``nn_epochs`` from the command line.

    Returns:
        dict: A copy of ``HPARAMS`` updated with ``overrides``, plus ``seed``, ``save_dir``
        (``save_dir/SEED<index>``, zero-padded to two digits) and ``features_dir``.
    """
    return {
        **HPARAMS,
        **overrides,
        "seed": seed,
        "save_dir": str(Path(save_dir) / f"SEED{index:02d}"),
        "features_dir": None if features_dir is None else str(features_dir),
    }


# %% packaging
def package_release(save_dir: Path, release_dir: Path, model_version: str) -> Path:
    """Assemble the trained SEED directories into a directory ``load_pretrained`` can open.

    Every seed is the same architecture trained from a different random start, so they share one
    feature list and one label space; the root manifest is therefore lifted from the first seed's
    own ``ephysatlas_model.json`` and given the fields the public loader needs -- the
    ``model_class`` it dispatches on, the ordered-feature digest, and the list of seed
    directories that form the ensemble.

    Args:
        save_dir (Path): Training output root, containing ``SEED*`` subdirectories.
        release_dir (Path): Directory to write the publishable model into.
        model_version (str): Version of the model (``X.Y.Z``), the Hub tag it is published under.

    Returns:
        Path: ``release_dir``.

    Raises:
        FileNotFoundError: If no ``SEED*`` directory carries a per-seed manifest.
        ValueError: If the seeds disagree on their feature list or label space, which would make
            averaging their probabilities meaningless, or a version is not in its format.
    """
    save_dir, release_dir = Path(save_dir), Path(release_dir)
    seed_dirs = sorted(
        p
        for p in save_dir.glob("SEED*")
        if p.is_dir() and p.joinpath(model_registry.MODEL_MANIFEST_FILE).exists()
    )
    if not seed_dirs:
        raise FileNotFoundError(
            f"no SEED*/{model_registry.MODEL_MANIFEST_FILE} under {save_dir}; train first"
        )

    manifests = [
        json.loads(p.joinpath(model_registry.MODEL_MANIFEST_FILE).read_text())
        for p in seed_dirs
    ]
    first = manifests[0]
    data_vintage = first["preprocessing"]["data_version"]
    check_versions(model_version, data_vintage)
    features = list(first["features"])
    # A seed trained on different features or a different label space cannot be averaged with
    # the others: the probability vectors would not describe the same classes.
    for seed_dir, manifest in zip(seed_dirs[1:], manifests[1:]):
        if manifest["features"] != features or manifest["labels"] != first["labels"]:
            raise ValueError(
                f"{seed_dir.name} was trained on a different feature list or label space than "
                f"{seed_dirs[0].name}; they cannot form one ensemble"
            )

    release_dir.mkdir(parents=True, exist_ok=True)
    for seed_dir, manifest in zip(seed_dirs, manifests):
        out = release_dir.joinpath(seed_dir.name)
        out.mkdir(exist_ok=True)
        # Weights and scaler only: everything else a seed wrote is training diagnostics.
        for name in (manifest["weights_file"], manifest["scaler_file"]):
            shutil.copy2(seed_dir.joinpath(name), out.joinpath(name))

    index = {
        # `task` is what the publishing tool dispatches the model card and golden example on;
        # `model_class` is what ephysatlas.load_pretrained dispatches the wrapper on.
        "task": TASK_CHANNEL_TRANSFORMER,
        "model_class": "ProbeTransformer",
        "model_id": release_dir.name,
        "model_version": model_version,
        "data_vintage": data_vintage,
        "granularity": "channel",
        "config": {
            "classes": first["labels"]["ids"],
            "class_acronyms": first["labels"]["acronyms"],
            "region_map": first["mapping"],
            "model_config": first["model_config"],
        },
        "inputs": {
            "index": ["pid", "channel"],
            "features": features,
            "feature_order_sha256": model_registry.feature_order_sha256(features),
            "position_column": POSITION_COLUMN,
        },
        "outputs": {
            "kind": "categorical",
            "columns": [
                "predicted_acronym",
                "predicted_atlas_id",
                "prediction_probability",
                "seed_agreement",
            ],
        },
        "artifacts": {
            "weights": first["weights_file"],
            "scaler": first["scaler_file"],
            "seeds": [p.name for p in seed_dirs],
        },
        "training": {
            "random_seed": first["seed"],
            "seeds": [m["seed"] for m in manifests],
            "preprocessing": first["preprocessing"],
        },
    }
    release_dir.joinpath(model_registry.MODEL_MANIFEST_FILE).write_text(
        json.dumps(index, indent=2) + "\n"
    )
    # Last, on purpose: the digests cover whatever is on disk at the time, so anything written
    # afterwards would ship unverified.
    write_checksums(release_dir)
    logger.info(
        f"packaged {len(seed_dirs)} seed(s) into {release_dir} "
        f"({len(features)} features, {len(first['labels']['ids'])} classes)"
    )
    return release_dir


# %% command line
def parse_args(argv=None) -> argparse.Namespace:
    """Parse the command line; ``--split-dir`` and ``--out-dir`` default from the vintage.

    Args:
        argv (list, optional): Arguments to parse instead of ``sys.argv`` (used by the tests).

    Returns:
        argparse.Namespace: With ``split_dir`` and ``out_dir`` always resolved to a Path.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--vintage", required=True, help="feature vintage to train on, e.g. 2026_W39")
    parser.add_argument(
        "--model-version", required=True, help="version of the model (X.Y.Z), its Hub tag"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="features root: tables are read from (or downloaded to) "
        "<data-dir>/<project>/<vintage>/agg_full",
    )
    parser.add_argument("--project", default=PROJECT, help=f"feature project (default {PROJECT})")
    parser.add_argument(
        "--split-dir",
        type=Path,
        default=None,
        help="folder with train.txt/val.txt/test.txt from make_train_val_test_split.py "
        "(default: sources/training/splits/<vintage>)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="where the SEED* runs and the release go "
        "(default: <data-dir>/models/<vintage>_probe_transformer)",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=SEEDS, help=f"one run per seed (default {SEEDS})"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help=f"override nn_epochs (default {HPARAMS['nn_epochs']}); handy for a quick smoke test",
    )
    args = parser.parse_args(argv)
    if args.split_dir is None:
        args.split_dir = SPLITS_ROOT / args.vintage
    if args.out_dir is None:
        args.out_dir = args.data_dir / "models" / f"{args.vintage}_probe_transformer"
    return args


# %% run the sweep, then package
if __name__ == "__main__":
    from spike_ephys.classifier.predictor import Predictor

    args = parse_args()
    # Check the split before touching the features, so a missing split fails in seconds, not
    # after a download.
    check_split_dir(args.split_dir)
    features_dir = resolve_features_dir(args.data_dir, args.project, args.vintage)

    overrides = {"data_version": args.vintage, "split_dir": str(args.split_dir)}
    if args.epochs is not None:
        overrides["nn_epochs"] = args.epochs
    for index, seed in enumerate(args.seeds):
        hparams = hparams_for_seed(index, seed, args.out_dir, features_dir, **overrides)
        logger.info(
            "Run %d/%d: seed=%d -> %s",
            index + 1,
            len(args.seeds),
            seed,
            hparams["save_dir"],
        )
        # No try/except: a failing seed aborts the sweep with its real traceback rather than
        # silently leaving a gap in the ensemble.
        Predictor(hparams).fit()
    logger.info("Finished %d run(s) under %s", len(args.seeds), args.out_dir)
    package_release(args.out_dir, args.out_dir / RELEASE_NAME, args.model_version)
