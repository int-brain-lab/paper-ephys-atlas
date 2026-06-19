"""Quick test-set eval for a trained ProbeSegmenter checkpoint.

Loads `best_model.pth` from --out_dir and runs one pass over the test split.
Per-class neuron & channel breakdown is printed and written to
`test_metrics_eval.json` next to the checkpoint.

Usage:
    python -m spike_ephys.pt_segmentation.eval_probe_segmenter \
        --out_dir /work/hdd/beez/hyu12/probe_seg_runs/run_001 \
        [same data/paths flags as train_probe_segmenter]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from spike_ephys.pt_segmentation.dataset import compute_channel_feature_stats
from spike_ephys.pt_segmentation.train import collate_single, intersection_and_union
from spike_ephys.pt_segmentation.train_probe_segmenter import (
    CombinedDatasetWithChannels,
    ProbeSegmenter,
    GlobalChannelAttention,
    _default_feature_cols,
    run_epoch_dual,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True,
                   help="Run dir containing best_model.pth + label2idx.json + channel_feat_stats.npz")
    p.add_argument("--npz_dir",     default="/projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg")
    p.add_argument("--cell_agg_dir",default="/projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates")
    p.add_argument("--channels_pqt",default="/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt")
    p.add_argument("--features_pqt",default="/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/raw_ephys_features_denoised.pqt")
    p.add_argument("--split_dir",   default="/projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--ckpt", default="best_model.pth",
                   help="Filename inside out_dir to load (default best_model.pth).")
    # Model hparams (must match training; defaults = run_001 original)
    p.add_argument("--feat_dim", type=int, default=32)
    p.add_argument("--planes", default="32,64,128")
    p.add_argument("--nsample", default="8,16,16")
    p.add_argument("--share_planes", type=int, default=8)
    p.add_argument("--ch_enc_hidden", default="512,64")
    p.add_argument("--ch_enc_dropout", type=float, default=0.336)
    p.add_argument("--use_target_loc", action="store_true")
    p.add_argument("--use_global_channel_attn", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Label mapping + atlas ────────────────────────────────────────────────
    label2idx = json.loads((out_dir / "label2idx.json").read_text())
    n_classes = len(label2idx)
    idx2label = {v: k for k, v in label2idx.items()}
    print(f"Loaded {n_classes} Cosmos labels")

    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    # ── Feature cols + stats ────────────────────────────────────────────────
    feature_cols = _default_feature_cols()
    stats = np.load(out_dir / "channel_feat_stats.npz", allow_pickle=False)
    assert list(stats["feature_cols"]) == feature_cols
    feat_mean, feat_std = stats["mean"], stats["std"]
    print(f"Loaded feature stats (F={len(feature_cols)})")

    # ── Build the eval-split dataset ────────────────────────────────────────
    import pandas as pd
    pqt_path = Path(args.cell_agg_dir) / "good_clusters.pqt"
    all_pids = set(pd.read_parquet(pqt_path, columns=["pid"])["pid"].unique().tolist())
    pids = [p for p in (Path(args.split_dir) / f"{args.split}.txt").read_text().split()
            if p in all_pids]
    print(f"{args.split}: {len(pids)} pids")

    ds = CombinedDatasetWithChannels(
        pqt_path=pqt_path,
        npz_dir=args.npz_dir,
        stlfp_path=Path(args.cell_agg_dir) / "good_stlfp.npy",
        stpc_path=Path(args.cell_agg_dir) / "good_stpc.npy",
        label2idx=label2idx,
        channels_pqt=args.channels_pqt if args.use_target_loc else None,
        features_pqt=args.features_pqt,
        feature_cols=feature_cols,
        feature_mean=feat_mean,
        feature_std=feat_std,
        channels_pqt_for_real=args.channels_pqt,
        return_bregma=args.use_target_loc,
        augment=False, pids=pids,
    )
    ds.ba = ba
    ds.use_soft_labels = True

    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=collate_single, num_workers=2)

    # ── Model + checkpoint ───────────────────────────────────────────────────
    planes = [int(x) for x in args.planes.split(",")]
    nsamples = [int(x) for x in args.nsample.split(",")]
    ch_h = tuple(int(x) for x in args.ch_enc_hidden.split(","))
    model = ProbeSegmenter(
        n_channel_features=len(feature_cols),
        ch_enc_hidden=ch_h,
        ch_enc_dropout=args.ch_enc_dropout,
        ch_enc_use_bn=True,
        n_classes=n_classes,
        feat_dim=args.feat_dim,
        use_target_loc=args.use_target_loc,
        normalize_loc=True,
        feature_type="all",
        exclude_stlfp=True,
        planes=planes,
        nsamples=nsamples,
        share_planes=args.share_planes,
    ).to(device)
    if args.use_global_channel_attn:
        model.global_channel_attn = GlobalChannelAttention(
            dim=planes[0], n_heads=4, ffn_mult=4, dropout=0.1
        ).to(device)
    ckpt = torch.load(out_dir / args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    epoch = ckpt.get("epoch", -1)
    best_miou = ckpt.get("best_miou", float("nan"))
    print(f"Loaded {args.ckpt}: epoch={epoch+1}, best_miou={best_miou}")

    # ── Aggregate metrics + per-class breakdown ─────────────────────────────
    crit = nn.CrossEntropyLoss()
    summary = run_epoch_dual(
        model, loader, crit, None, device, n_classes, rank=0,
        use_soft_labels=True,
        neur_class_weights=None,
        ch_class_weights=None,
        use_target_loc=args.use_target_loc,
        channel_loss_weight=1.0,
    )
    print(f"\n[{args.split.upper()}]  L={summary['loss']:.4f}  "
          f"N-mIoU={summary['neur_miou']:.4f} N-F1={summary['neur_f1']:.4f}  "
          f"C-mIoU={summary['ch_miou']:.4f} C-F1={summary['ch_f1']:.4f}\n")

    # Per-class breakdown
    print("--- per-class neurons + channels ---")
    n_int = np.zeros(n_classes); n_un = np.zeros(n_classes)
    n_pr = np.zeros(n_classes); n_tg = np.zeros(n_classes)
    c_int = np.zeros(n_classes); c_un = np.zeros(n_classes)
    c_pr = np.zeros(n_classes); c_tg = np.zeros(n_classes)
    model.eval()
    with torch.no_grad():
        for batch in loader:
            ch_pos, ch_feats, ch_soft = batch[-3], batch[-2], batch[-1]
            head = batch[:-3]
            p, wvf, acg, _, stpc, labels = head[:6]
            idx = 6
            soft = head[idx] if (True and len(head) > idx) else None
            if soft is not None:
                idx += 1
            bregma = head[idx] if (args.use_target_loc and len(head) > idx) else None
            if p.shape[0] < 4:
                continue
            p = p.to(device); wvf = wvf.to(device); acg = acg.to(device); stpc = stpc.to(device)
            ch_pos = ch_pos.to(device); ch_feats = ch_feats.to(device); ch_soft = ch_soft.to(device)
            labels = labels.to(device)
            if bregma is not None:
                bregma = bregma.to(device)
            nl, cl = model(p, wvf=wvf, acg=acg, stpc=stpc,
                           channel_pos=ch_pos, channel_feats=ch_feats,
                           target_loc=bregma)
            n_pred = nl.argmax(-1).cpu().numpy()
            n_tgt = labels.cpu().numpy()
            ii, uu, hh = intersection_and_union(n_pred, n_tgt, n_classes)
            n_int += ii; n_un += uu; n_tg += hh
            n_pr += np.histogram(n_pred.reshape(-1), bins=np.arange(n_classes+1))[0]
            c_pred = cl.argmax(-1).cpu().numpy()
            c_tgt = ch_soft.argmax(-1).cpu().numpy()
            ii, uu, hh = intersection_and_union(c_pred, c_tgt, n_classes)
            c_int += ii; c_un += uu; c_tg += hh
            c_pr += np.histogram(c_pred.reshape(-1), bins=np.arange(n_classes+1))[0]

    def _row(int_, un_, pr_, tg_):
        iou = int_ / (un_ + 1e-8)
        prec = int_ / (pr_ + 1e-8)
        rec = int_ / (tg_ + 1e-8)
        f1 = 2 * prec * rec / (prec + rec + 1e-8)
        return iou, f1, tg_

    n_iou, n_f1, n_sup = _row(n_int, n_un, n_pr, n_tg)
    c_iou, c_f1, c_sup = _row(c_int, c_un, c_pr, c_tg)

    print(f"\n{'class':<12} {'N-IoU':>7} {'N-F1':>7} {'N-sup':>9}  "
          f"{'C-IoU':>7} {'C-F1':>7} {'C-sup':>7}")
    print("-" * 64)
    per_class = {}
    for i in range(n_classes):
        name = idx2label.get(i, f"c{i}")
        print(f"{name:<12} {n_iou[i]:>7.4f} {n_f1[i]:>7.4f} {int(n_sup[i]):>9,}  "
              f"{c_iou[i]:>7.4f} {c_f1[i]:>7.4f} {int(c_sup[i]):>7,}")
        per_class[name] = {
            "n_iou": float(n_iou[i]), "n_f1": float(n_f1[i]), "n_support": int(n_sup[i]),
            "c_iou": float(c_iou[i]), "c_f1": float(c_f1[i]), "c_support": int(c_sup[i]),
        }

    out_json = out_dir / f"{args.split}_metrics_eval.json"
    payload = {"overall": summary, "per_class": per_class,
               "ckpt_epoch": int(epoch) + 1, "ckpt": args.ckpt}
    out_json.write_text(json.dumps(payload, indent=2))
    print(f"\n→ {out_json}")


if __name__ == "__main__":
    main()
