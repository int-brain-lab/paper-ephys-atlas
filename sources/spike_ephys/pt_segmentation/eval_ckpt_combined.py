"""
Standalone test-set eval for a NeuronSegmenter checkpoint trained with
feature_type=all (CombinedDataset). Useful for re-evaluating a non-best
checkpoint (e.g. last_model.pth) to test how much the val-metric choice
affected the saved-best snapshot.

Usage:
    python eval_ckpt_combined.py \
        --ckpt /path/to/last_model.pth \
        --label2idx /path/to/label2idx.json \
        --feat_dim 64
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from spike_ephys.pt_segmentation.dataset import (
    CombinedDataset, build_label_mapping_from_pqt,
)
from spike_ephys.pt_segmentation.model import NeuronSegmenter
from spike_ephys.pt_segmentation.train import (
    intersection_and_union, collate_single, run_epoch,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label2idx", required=True)
    p.add_argument("--feat_dim", type=int, default=64)
    p.add_argument("--exclude_stlfp", action="store_true", default=True)
    p.add_argument("--use_target_loc", action="store_true", default=True)
    p.add_argument("--normalize_loc", action="store_true", default=True)
    p.add_argument("--use_soft_labels", action="store_true", default=True)
    p.add_argument("--npz_dir",     default="/projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg")
    p.add_argument("--cell_agg_dir",default="/projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates")
    p.add_argument("--split_dir",   default="/projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24")
    p.add_argument("--channels_pqt",default="/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out_json", default=None,
                   help="If set, dump returned metrics dict to this JSON path")
    args = p.parse_args()

    device = torch.device(args.device)
    label2idx = json.loads(Path(args.label2idx).read_text())
    n_classes = len(label2idx)
    root_idx  = label2idx.get("root", None)

    # Build test dataset
    pqt = Path(args.cell_agg_dir) / "good_clusters.pqt"
    stlfp = Path(args.cell_agg_dir) / "good_stlfp.npy"
    stpc  = Path(args.cell_agg_dir) / "good_stpc.npy"
    test_pids = (Path(args.split_dir) / "test.txt").read_text().split()
    print(f"[eval] {len(test_pids)} test PIDs")
    test_ds = CombinedDataset(
        pqt, args.npz_dir, stlfp, stpc, label2idx,
        augment=False, return_bregma=True,
        pids=test_pids, channels_pqt=args.channels_pqt,
    )
    test_ds.use_soft_labels = True
    from iblatlas.atlas import AllenAtlas
    test_ds.ba = AllenAtlas(25)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             collate_fn=collate_single, num_workers=4)

    # Build model + load ckpt
    model = NeuronSegmenter(
        n_classes=n_classes, feat_dim=args.feat_dim,
        feature_type="all", exclude_stlfp=args.exclude_stlfp,
        use_target_loc=args.use_target_loc, normalize_loc=args.normalize_loc,
    ).to(device)
    ckpt = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    ep = ckpt.get("epoch", "?")
    print(f"[eval] loaded ckpt from epoch {ep+1 if isinstance(ep,int) else ep}")

    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    metrics = run_epoch(
        model, test_loader, crit, None, device,
        n_classes, rank=0,
        use_soft_labels=True,
        use_target_loc=True,
        feature_type="all",
        root_idx=root_idx,
    )
    print(f"[eval] TEST results:")
    for k, v in metrics.items():
        print(f"  {k:<20} = {v:.4f}")

    if args.out_json:
        out = {k: float(v) for k, v in metrics.items()}
        out["ckpt"] = str(args.ckpt)
        out["epoch"] = ep + 1 if isinstance(ep, int) else ep
        Path(args.out_json).write_text(json.dumps(out, indent=2))
        print(f"[eval] metrics → {args.out_json}")


if __name__ == "__main__":
    main()
