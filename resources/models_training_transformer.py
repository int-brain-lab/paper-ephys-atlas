"""
Channel-based Transformer region classifier — reference training.

Trains a ProbeTransformer (regular transformer over per-channel voltage
features) to classify brain regions, via the classifier Predictor. This is
the paper's `txf` model: it consumes the channel features table (no spike
sorting) and predicts a Cosmos region per channel, using the target probe
location and atlas soft labels. Matches the plain `pred_txf` recipe.

Delegates to spike_ephys.classifier.cli, which builds a Predictor from the
hyperparameters and runs fit() (load features -> preset split -> train with
val early-stopping -> held-out test eval + prediction export).

Inputs:
    --data_version  features vintage under the local data dir (default 2026_W09)
    --split_dir     dir with train.txt / val.txt / test.txt PID splits
    --save_dir      output directory

Outputs (in --save_dir):
    best_model.pt, config.json, feature_scaler.npz,
    <mapping>_predictions_with_voltage_features_*.pqt,
    <mapping>_confusion_matrix_*.png, training_curves.png, training_history.npz

Usage:
    python resources/models_training_transformer.py \\
        --split_dir $DATA/test_pipeline_w_NEMO/train_val_test_03_24 \\
        --save_dir  $DATA/txf_cosmos/run
"""

from __future__ import annotations

import argparse
import sys

from spike_ephys.classifier import cli as txf_cli

# Plain `pred_txf` recipe: regular transformer over channel features, with
# target location, class reweighting, and atlas soft labels (no MERFISH).
TXF_HPARAMS = [
    "--use_preset_split",
    "--add_target",
    "--reweight",
    "--no-filter_data",
    "--model_type", "transformer",
    "--d_model", "128",
    "--n_heads", "4",
    "--n_transformer_layers", "4",
    "--nn_patience", "20",
    "--nn_lr", "1e-4",
    "--nn_weight_decay", "1e-4",
    "--probe_batch_size", "8",
    "--use_soft_labels",
]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--save_dir", required=True, help="output directory")
    p.add_argument("--split_dir", required=True, help="dir with train/val/test.txt")
    p.add_argument("--data_version", default="2026_W09", help="features vintage (default 2026_W09)")
    p.add_argument("--mapping", default="Cosmos", help="region parcellation (default Cosmos)")
    p.add_argument("--nn_epochs", default="200", help="max epochs (default 200)")
    p.add_argument("--seed", default="42", help="random seed (default 42)")
    p.add_argument(
        "extra", nargs=argparse.REMAINDER, default=[],
        help="extra args forwarded verbatim to spike_ephys.classifier.cli "
             "(e.g. --merfish_weight 0.1)",
    )
    return p


def main() -> None:
    a = build_parser().parse_args()
    sys.argv = [
        "cli.py",
        "--save_dir", a.save_dir,
        "--split_dir", a.split_dir,
        "--data_version", a.data_version,
        "--mapping", a.mapping,
        "--nn_epochs", a.nn_epochs,
        "--seed", a.seed,
        *TXF_HPARAMS,
        *a.extra,
    ]
    txf_cli.main()


if __name__ == "__main__":
    main()
