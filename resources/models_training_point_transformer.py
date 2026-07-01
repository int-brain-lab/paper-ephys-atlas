"""
Point Transformer (NeuronSegmenter) brain-region decoder — reference training.

Trains the per-neuron Point Transformer segmenter on spike-sorted neurons,
using waveform + 3D-ACG + stPC features (+ target probe location), with
atlas soft labels and simulated-probe augmentation. This is the paper's
`run_048_arch` recipe (arch-sweep best, trial_024).

Delegates to spike_ephys.pt_segmentation.train, which holds the full training
loop (DDP-aware, soft-label loss, held-out test evaluation). This script just
pins the canonical hyperparameters and forwards the data paths.

Inputs (on disk):
    --npz_dir       per-probe *_wvf_3dacg.npz (waveforms, 3D ACG, xyz, acronyms)
    --cell_agg_dir  cell_aggregates/ (good_clusters.pqt + good_stpc.npy) → stPC
    --channels_pqt  channels table (target xyz for --use_target_loc)
    --split_dir     train.txt / val.txt / test.txt PID splits

Outputs (in --out_dir):
    best_model.pth, last_model.pth, test_metrics.json,
    test_predictions.npz, train_log.csv, label2idx.json

Usage (single GPU):
    python resources/models_training_point_transformer.py \\
        --npz_dir      $DATA/wvf_3dacg \\
        --cell_agg_dir $DATA/cell_aggregates \\
        --channels_pqt $DATA/2026_W09/channels.pqt \\
        --split_dir    $DATA/test_pipeline_w_NEMO/train_val_test_03_24 \\
        --out_dir      $DATA/pt_seg_runs/run_arch_s1

Multi-GPU: launch under torchrun, e.g.
    torchrun --nproc_per_node=4 resources/models_training_point_transformer.py ...
"""

from __future__ import annotations

import argparse
import sys

from spike_ephys.pt_segmentation import train as pt_train

# run_048_arch (trial_024) canonical recipe: wvf + 3D-ACG + stPC (drop stLFP),
# atlas soft labels, target location. Epochs/seed/device are exposed as CLI
# args below so they are NOT repeated here (argparse would see duplicates).
ARCH_HPARAMS = [
    "--feature_type", "all", "--exclude_stlfp",
    "--patience", "15", "--metric", "macro_f1_no_root",
    "--lr", "6.334e-4", "--wd", "8.442e-4",
    "--feat_dim", "32", "--share_planes", "4",
    "--nsample", "8,16,16", "--planes", "48,96,192",
    "--use_soft_labels", "--use_target_loc", "--normalize_loc",
]

# Extra args appended for the MLP baseline (imported by models_training_mlp.py).
EXTRA_ARGS: list[str] = []


def build_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=description,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--npz_dir", required=True, help="dir of *_wvf_3dacg.npz")
    p.add_argument("--out_dir", required=True, help="output run directory")
    p.add_argument("--split_dir", required=True, help="dir with train/val/test.txt")
    p.add_argument("--cell_agg_dir", required=True, help="cell_aggregates dir (stPC)")
    p.add_argument("--channels_pqt", required=True, help="channels table (target xyz)")
    p.add_argument("--epochs", default="80", help="max epochs (default 80)")
    p.add_argument("--seed", default="1", help="random seed (default 1)")
    p.add_argument("--device", default="cuda", help="cuda|cpu (default cuda)")
    p.add_argument(
        "extra", nargs=argparse.REMAINDER, default=[],
        help="extra args forwarded verbatim to spike_ephys.pt_segmentation.train "
             "(e.g. --n_sim 2000 --p_sim 0.5)",
    )
    return p


def run(description: str, extra_args: list[str]) -> None:
    a = build_parser(description).parse_args()
    argv = [
        "train.py",
        "--npz_dir", a.npz_dir,
        "--out_dir", a.out_dir,
        "--split_dir", a.split_dir,
        "--cell_agg_dir", a.cell_agg_dir,
        "--channels_pqt", a.channels_pqt,
        "--epochs", a.epochs,
        "--seed", a.seed,
        "--device", a.device,
        *ARCH_HPARAMS,
        *extra_args,
        *a.extra,
    ]
    sys.argv = argv
    pt_train.main()


if __name__ == "__main__":
    run(__doc__, EXTRA_ARGS)
