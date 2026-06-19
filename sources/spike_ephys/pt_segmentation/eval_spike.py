"""Evaluate a trained PT-Transformer spike model on val/test sets."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from spike_ephys.pt_segmentation.spike_dataset import SpikeProbeDataset
from spike_ephys.pt_segmentation.model import NeuronSegmenter
from spike_ephys.pt_segmentation.train import run_epoch, collate_single


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True, help="dir containing best_model.pth + label2idx.json")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--h5_dir", default="/work/hdd/beez/hyu12/dartsort_loc/repro_ephys")
    p.add_argument("--split_dir",
                   default="/work/hdd/beez/hyu12/dartsort_loc/repro_ephys/splits")
    p.add_argument("--channels_pqt",
                   default="/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt")
    p.add_argument("--K", type=int, default=20000, help="Spikes per probe")
    p.add_argument("--min_amp", type=float, default=8.0)
    p.add_argument("--use_soft_labels", action="store_true", default=True)
    p.add_argument("--ckpt", default="best_model.pth", help="Checkpoint name in run_dir")
    return p.parse_args()


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    label2idx = json.loads((run_dir / "label2idx.json").read_text())
    n_classes = len(label2idx)
    idx2label = {v: k for k, v in label2idx.items()}

    # Atlas + dataset
    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    pids = (Path(args.split_dir) / f"{args.split}.txt").read_text().split()
    ds = SpikeProbeDataset(
        h5_dir=args.h5_dir, pids=pids, label2idx=label2idx,
        channels_pqt=args.channels_pqt, n_spikes=args.K, augment=False,
        use_soft_labels=args.use_soft_labels, return_bregma=True,
        min_amp=args.min_amp, seed=0,
    )
    ds.ba = ba

    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=collate_single, num_workers=2)

    # Model — multichan + wvf_only (matches train config)
    model = NeuronSegmenter(
        n_classes=n_classes, wvf_T=121, wvf_only=True,
        feat_dim=32, use_target_loc=True, normalize_loc=True,
        feature_type="wvf_acg", multichan_wvf=True, wvf_n_channels=40,
        multichan_initial_conv=False, multichan_hidden=(1024, 512),
    ).to(device)

    ckpt = torch.load(run_dir / args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print(f"Loaded {args.ckpt} from {run_dir} (epoch {ckpt.get('epoch', '?')}, "
          f"best mIoU = {ckpt.get('best_miou', '?'):.4f})")
    print(f"Evaluating on {args.split} ({len(pids)} pids, K={args.K}) ...")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    metrics = run_epoch(
        model, loader, criterion, None, device, n_classes, 0,
        use_soft_labels=args.use_soft_labels, class_weights=None,
        use_target_loc=True, n_merfish=0, merfish_weight=0.0,
        merfish_only=False, use_merfish_pca=False, feature_type="wvf_acg",
    )
    print(f"\n=== {args.split} metrics ===")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.4f}")

    out_path = run_dir / f"{args.split}_metrics.json"
    out_path.write_text(json.dumps(metrics, indent=2))
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
