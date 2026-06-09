"""Ensemble eval — average softmax probabilities across multiple seed runs.

Loads N checkpoints, forwards each test probe through every model, averages
softmax outputs, and computes confusion matrices + brain-10 metrics.

Usage:
    python -m spike_ephys.pt_segmentation.eval_ensemble \
        --run_dirs path/to/run1 path/to/run2 ... \
        --out_dir  path/to/save \
        --model_kind dualstream \
        --ca_depth_bias_mode learnable_per_head ...
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from spike_ephys.pt_segmentation.train import collate_single
from spike_ephys.pt_segmentation.train_probe_segmenter import (
    CombinedDatasetWithChannels,
    _default_feature_cols,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dirs", nargs="+", required=True,
                   help="One or more run dirs (each must contain best_model.pth + label2idx files)")
    p.add_argument("--out_dir", required=True,
                   help="Where to write ensemble confusion + metrics")
    p.add_argument("--ckpt", default="best_model.pth")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    # Data paths
    p.add_argument("--npz_dir", default="/projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg")
    p.add_argument("--cell_agg_dir", default="/projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates")
    p.add_argument("--channels_pqt", default="/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt")
    p.add_argument("--features_pqt", default="/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/raw_ephys_features_denoised.pqt")
    p.add_argument("--split_dir", default="/projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24")
    # Model hparams (must match training)
    p.add_argument("--feat_dim", type=int, default=32)
    p.add_argument("--planes", default="48,96,192")
    p.add_argument("--nsample", default="8,16,16")
    p.add_argument("--share_planes", type=int, default=4)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--channel_layers", type=int, default=4)
    p.add_argument("--channel_heads", type=int, default=4)
    p.add_argument("--cross_attn_layers", type=int, default=1)
    p.add_argument("--cross_attn_heads", type=int, default=4)
    p.add_argument("--cross_attn_fusion", default="concat", choices=["add", "concat"])
    p.add_argument("--ca_depth_bias_sigma_um", type=float, default=0.0)
    p.add_argument("--ca_depth_bias_mode", default="fixed",
                   choices=["fixed", "learnable_per_head"])
    p.add_argument("--bidirectional_cross_attn", action="store_true")
    p.add_argument("--use_target_loc", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    run_dirs = [Path(d) for d in args.run_dirs]
    n_models = len(run_dirs)
    print(f"Ensembling {n_models} run dirs")

    # Read label2idx from the FIRST run dir (assume they all match)
    rd0 = run_dirs[0]
    if (rd0 / "label2idx_neur.json").exists() and (rd0 / "label2idx_ch.json").exists():
        label2idx_neur = json.loads((rd0 / "label2idx_neur.json").read_text())
        label2idx_ch = json.loads((rd0 / "label2idx_ch.json").read_text())
    else:
        label2idx_ch = json.loads((rd0 / "label2idx.json").read_text())
        label2idx_neur = label2idx_ch
    n_classes_neur = len(label2idx_neur)
    n_classes_ch = len(label2idx_ch)
    idx2label_neur = {v: k for k, v in label2idx_neur.items()}
    idx2label_ch = {v: k for k, v in label2idx_ch.items()}
    names_neur = [idx2label_neur[i] for i in range(n_classes_neur)]
    names_ch = [idx2label_ch[i] for i in range(n_classes_ch)]
    print(f"neur classes ({n_classes_neur}): {names_neur}")
    print(f"ch   classes ({n_classes_ch}): {names_ch}")

    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    # Voltage feature stats: use the first run's stats (identical across seeds)
    feature_cols = _default_feature_cols()
    stats = np.load(rd0 / "channel_feat_stats.npz", allow_pickle=False)
    feat_mean, feat_std = stats["mean"], stats["std"]

    import pandas as pd
    pqt_path = Path(args.cell_agg_dir) / "good_clusters.pqt"
    all_pids = set(pd.read_parquet(pqt_path, columns=["pid"])["pid"].unique().tolist())
    pids = [p for p in (Path(args.split_dir) / f"{args.split}.txt").read_text().split()
            if p in all_pids]
    print(f"{args.split}: {len(pids)} pids")

    ds = CombinedDatasetWithChannels(
        pqt_path=pqt_path, npz_dir=args.npz_dir,
        stlfp_path=Path(args.cell_agg_dir) / "good_stlfp.npy",
        stpc_path=Path(args.cell_agg_dir) / "good_stpc.npy",
        label2idx=label2idx_ch,
        channels_pqt=args.channels_pqt if args.use_target_loc else None,
        features_pqt=args.features_pqt,
        feature_cols=feature_cols, feature_mean=feat_mean, feature_std=feat_std,
        channels_pqt_for_real=args.channels_pqt,
        return_bregma=args.use_target_loc,
        augment=False, pids=pids,
    )
    ds.ba = ba; ds.use_soft_labels = True
    loader = DataLoader(ds, batch_size=1, shuffle=False,
                        collate_fn=collate_single, num_workers=2)

    # Build N models
    from spike_ephys.pt_segmentation.train_probe_segmenter_dualstream import (
        DualStreamProbeSegmenter,
    )
    planes = [int(x) for x in args.planes.split(",")]
    nsamples = [int(x) for x in args.nsample.split(",")]
    models = []
    for rd in run_dirs:
        m = DualStreamProbeSegmenter(
            n_classes_neur=n_classes_neur, n_classes_ch=n_classes_ch,
            n_channel_features=len(feature_cols),
            d_model=args.d_model,
            channel_layers=args.channel_layers, channel_heads=args.channel_heads,
            cross_attn_layers=args.cross_attn_layers,
            cross_attn_heads=args.cross_attn_heads,
            cross_attn_fusion=args.cross_attn_fusion,
            ca_depth_bias_sigma_um=args.ca_depth_bias_sigma_um,
            ca_depth_bias_mode=args.ca_depth_bias_mode,
            bidirectional_cross_attn=args.bidirectional_cross_attn,
            feat_dim=args.feat_dim, use_target_loc=args.use_target_loc, normalize_loc=True,
            planes=planes, nsamples=nsamples, share_planes=args.share_planes,
        ).to(device)
        ckpt = torch.load(rd / args.ckpt, map_location=device)
        m.load_state_dict(ckpt["model"])
        m.eval()
        ep = ckpt.get("epoch", -1) + 1
        print(f"  loaded {rd.name}/{args.ckpt} epoch={ep}")
        models.append(m)

    # Confusion matrices
    neur_cm = np.zeros((n_classes_neur, n_classes_neur), dtype=np.int64)
    ch_cm   = np.zeros((n_classes_ch,   n_classes_ch),   dtype=np.int64)
    n_skipped = 0
    with torch.no_grad():
        for batch in loader:
            ch_pos, ch_feats, ch_soft = batch[-3], batch[-2], batch[-1]
            head = batch[:-3]
            p, wvf, acg, _, stpc, labels = head[:6]
            idx = 6
            if len(head) > idx:                 # soft labels
                idx += 1
            bregma = head[idx] if (args.use_target_loc and len(head) > idx) else None
            if p.shape[0] < 4:
                n_skipped += 1
                continue
            p = p.to(device); wvf = wvf.to(device); acg = acg.to(device); stpc = stpc.to(device)
            ch_pos = ch_pos.to(device); ch_feats = ch_feats.to(device); ch_soft = ch_soft.to(device)
            labels = labels.to(device)
            if bregma is not None:
                bregma = bregma.to(device)

            # Forward through each model, average softmax probs
            neur_probs_sum = None
            ch_probs_sum = None
            for m in models:
                nl, cl = m(p, wvf=wvf, acg=acg, stpc=stpc,
                           channel_pos=ch_pos, channel_feats=ch_feats,
                           target_loc=bregma)
                nl_p = nl.softmax(-1)
                cl_p = cl.softmax(-1)
                neur_probs_sum = nl_p if neur_probs_sum is None else neur_probs_sum + nl_p
                ch_probs_sum   = cl_p if ch_probs_sum   is None else ch_probs_sum   + cl_p
            neur_probs = neur_probs_sum / n_models
            ch_probs   = ch_probs_sum   / n_models

            n_pred = neur_probs.argmax(-1).cpu().numpy()
            n_tgt  = labels.cpu().numpy()
            c_pred = ch_probs.argmax(-1).cpu().numpy()
            c_tgt  = ch_soft.argmax(-1).cpu().numpy()

            # Drop void-labeled neurons when label space differs (12-cls labels but 11-cls neur logits)
            if n_classes_neur != n_classes_ch and "void" in names_ch:
                void_idx = names_ch.index("void")
                m_keep = n_tgt != void_idx
                n_pred = n_pred[m_keep]
                n_tgt = n_tgt[m_keep]
            np.add.at(neur_cm, (n_tgt, n_pred), 1)
            np.add.at(ch_cm,   (c_tgt, c_pred), 1)

    print(f"\nNeuron total: {neur_cm.sum():,}   Channel total: {ch_cm.sum():,}")

    # Save raw
    cm_npz = out_dir / f"confusion_ensemble_{n_models}seed.npz"
    np.savez(cm_npz, neur_cm=neur_cm, ch_cm=ch_cm,
             label_names_neur=np.array(names_neur),
             label_names_ch=np.array(names_ch),
             run_dirs=np.array([str(r) for r in run_dirs]))
    print(f"  → {cm_npz}")

    # Compute brain-10 + per-class
    def _agg(cm, names, exclude_idx=None):
        n = cm.shape[0]
        keep = [i for i in range(n) if i != exclude_idx]
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        iou = tp / (tp + fp + fn + 1e-8)
        f1 = 2 * tp / (2*tp + fp + fn + 1e-8)
        sup = cm.sum(1)
        present = [i for i in keep if sup[i] > 0]
        return (float(np.mean(iou[present])) if present else 0.0,
                float(np.mean(f1[present])) if present else 0.0,
                {names[i]: {"iou": float(iou[i]), "f1": float(f1[i]),
                            "support": int(sup[i])} for i in range(n)})
    n_root_idx = names_neur.index("root") if "root" in names_neur else None
    c_root_idx = names_ch.index("root") if "root" in names_ch else None
    n_all_miou, n_all_f1, n_per = _agg(neur_cm, names_neur, None)
    c_all_miou, c_all_f1, c_per = _agg(ch_cm, names_ch, None)
    n_b10_miou, n_b10_f1, _ = _agg(neur_cm, names_neur, n_root_idx)
    c_b10_miou, c_b10_f1, _ = _agg(ch_cm, names_ch, c_root_idx)
    payload = {
        "n_models": n_models,
        "run_dirs": [str(r) for r in run_dirs],
        "neur": {"all_miou": n_all_miou, "all_f1": n_all_f1,
                 "brain10_miou": n_b10_miou, "brain10_f1": n_b10_f1,
                 "per_class": n_per},
        "ch":   {"all_miou": c_all_miou, "all_f1": c_all_f1,
                 "brain10_miou": c_b10_miou, "brain10_f1": c_b10_f1,
                 "per_class": c_per},
    }
    json_path = out_dir / f"test_metrics_ensemble_{n_models}seed.json"
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"  → {json_path}")
    print(f"NEUR  all  mIoU={n_all_miou:.4f} F1={n_all_f1:.4f}   brain-10 mIoU={n_b10_miou:.4f} F1={n_b10_f1:.4f}")
    print(f"CH    all  mIoU={c_all_miou:.4f} F1={c_all_f1:.4f}   brain-10 mIoU={c_b10_miou:.4f} F1={c_b10_f1:.4f}")


if __name__ == "__main__":
    main()
