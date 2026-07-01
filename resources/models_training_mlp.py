"""
MLP baseline brain-region decoder — reference training.

Same inputs, features (wvf + 3D-ACG + stPC + target location), soft labels,
and training recipe as the Point Transformer (run_048_arch), but swaps the
Point-Transformer backbone for a per-neuron MLP head (`--mlp_classifier`).
This is the paper's `run_048_mlp` baseline — the architecture ablation that
isolates the value of the point-cloud spatial reasoning.

Delegates to spike_ephys.pt_segmentation.train (see
models_training_point_transformer.py for the shared launcher).

Inputs / outputs / usage: identical to models_training_point_transformer.py,
e.g.
    python resources/models_training_mlp.py \\
        --npz_dir      $DATA/wvf_3dacg \\
        --cell_agg_dir $DATA/cell_aggregates \\
        --channels_pqt $DATA/2026_W09/channels.pqt \\
        --split_dir    $DATA/test_pipeline_w_NEMO/train_val_test_03_24 \\
        --out_dir      $DATA/pt_seg_runs/run_mlp_s1
"""

from __future__ import annotations

from models_training_point_transformer import run

# MLP baseline = same recipe as the Point Transformer, MLP head instead of PT.
MLP_ARGS = ["--mlp_classifier"]


if __name__ == "__main__":
    run(__doc__, MLP_ARGS)
