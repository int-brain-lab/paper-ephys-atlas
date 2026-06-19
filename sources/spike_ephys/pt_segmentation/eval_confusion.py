"""Compute + save confusion matrices for neuron and channel heads.

Supports two model kinds:
  - probesegmenter: ProbeSegmenter (optionally with --use_global_channel_attn)
  - dualstream:     DualStreamProbeSegmenter

Inputs: --out_dir (must contain best_model.pth + label2idx.json + channel_feat_stats.npz)
Outputs (in out_dir):
  confusion.npz   — neur_cm, ch_cm (int64 arrays, rows=true, cols=pred), label_names
  confusion.png   — side-by-side row-normalized heatmaps

Usage:
  python -m spike_ephys.pt_segmentation.eval_confusion \
      --out_dir /work/hdd/beez/hyu12/probe_seg_runs/dualstream_add_001 \
      --model_kind dualstream
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from spike_ephys.pt_segmentation.dataset import compute_channel_feature_stats   # noqa: F401
from spike_ephys.pt_segmentation.train import collate_single
from spike_ephys.pt_segmentation.train_probe_segmenter import (
    CombinedDatasetWithChannels,
    ProbeSegmenter,
    GlobalChannelAttention,
    _default_feature_cols,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", required=True)
    p.add_argument("--model_kind", default="probesegmenter",
                   choices=["probesegmenter", "dualstream"])
    p.add_argument("--ckpt", default="best_model.pth")
    # Data paths
    p.add_argument("--npz_dir",     default="/projects/bdeu/hyu12/data/ephys-atlas/wvf_3dacg")
    p.add_argument("--cell_agg_dir",default="/projects/bdeu/hyu12/data/ephys-atlas/cell_aggregates")
    p.add_argument("--channels_pqt",default="/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/channels.pqt")
    p.add_argument("--features_pqt",default="/projects/bdeu/hyu12/data/ephys-atlas/2026_W09/raw_ephys_features_denoised.pqt")
    p.add_argument("--split_dir",   default="/projects/bdeu/hyu12/data/ephys-atlas/test_pipeline_w_NEMO/train_val_test_03_24")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    # ProbeSegmenter hparams (must match training)
    p.add_argument("--feat_dim", type=int, default=32)
    p.add_argument("--planes", default="48,96,192")
    p.add_argument("--nsample", default="8,16,16")
    p.add_argument("--share_planes", type=int, default=4)
    p.add_argument("--ch_enc_hidden", default="512,64")
    p.add_argument("--ch_enc_dropout", type=float, default=0.336)
    p.add_argument("--use_target_loc", action="store_true")
    p.add_argument("--use_global_channel_attn", action="store_true")
    # DualStream hparams
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--channel_layers", type=int, default=4)
    p.add_argument("--channel_heads", type=int, default=4)
    p.add_argument("--channel_dropout", type=float, default=0.1)
    p.add_argument("--cross_attn_layers", type=int, default=1)
    p.add_argument("--cross_attn_heads", type=int, default=4)
    p.add_argument("--cross_attn_dropout", type=float, default=0.1)
    p.add_argument("--cross_attn_ffn_mult", type=int, default=4)
    p.add_argument("--cross_attn_fusion", default="add", choices=["add", "concat"])
    p.add_argument("--ca_depth_bias_sigma_um", type=float, default=0.0)
    p.add_argument("--ca_depth_bias_mode", default="fixed",
                   choices=["fixed", "learnable_per_head"])
    p.add_argument("--bidirectional_cross_attn", action="store_true")
    return p.parse_args()


def _build_model(args, n_classes_neur, n_classes_ch, feature_cols, planes, nsamples, device):
    if args.model_kind == "probesegmenter":
        # ProbeSegmenter shares one label space across both heads
        n_classes = n_classes_ch   # they're equal in the legacy single-space case
        ch_h = tuple(int(x) for x in args.ch_enc_hidden.split(","))
        model = ProbeSegmenter(
            n_channel_features=len(feature_cols),
            ch_enc_hidden=ch_h, ch_enc_dropout=args.ch_enc_dropout, ch_enc_use_bn=True,
            n_classes=n_classes, feat_dim=args.feat_dim,
            use_target_loc=args.use_target_loc, normalize_loc=True,
            feature_type="all", exclude_stlfp=True,
            planes=planes, nsamples=nsamples, share_planes=args.share_planes,
        ).to(device)
        if args.use_global_channel_attn:
            model.global_channel_attn = GlobalChannelAttention(
                dim=planes[0], n_heads=4, ffn_mult=4, dropout=0.1
            ).to(device)
        return model
    # dualstream
    from spike_ephys.pt_segmentation.train_probe_segmenter_dualstream import (
        DualStreamProbeSegmenter,
    )
    return DualStreamProbeSegmenter(
        n_classes_neur=n_classes_neur, n_classes_ch=n_classes_ch,
        n_channel_features=len(feature_cols),
        d_model=args.d_model,
        channel_layers=args.channel_layers, channel_heads=args.channel_heads,
        channel_dropout=args.channel_dropout,
        cross_attn_layers=args.cross_attn_layers, cross_attn_heads=args.cross_attn_heads,
        cross_attn_dropout=args.cross_attn_dropout,
        cross_attn_ffn_mult=args.cross_attn_ffn_mult,
        cross_attn_fusion=args.cross_attn_fusion,
        ca_depth_bias_sigma_um=args.ca_depth_bias_sigma_um,
        ca_depth_bias_mode=args.ca_depth_bias_mode,
        bidirectional_cross_attn=args.bidirectional_cross_attn,
        feat_dim=args.feat_dim, use_target_loc=args.use_target_loc, normalize_loc=True,
        planes=planes, nsamples=nsamples, share_planes=args.share_planes,
    ).to(device)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Detect dual-label-space layout (new) vs single label2idx.json (legacy).
    if (out_dir / "label2idx_neur.json").exists() and (out_dir / "label2idx_ch.json").exists():
        label2idx_neur = json.loads((out_dir / "label2idx_neur.json").read_text())
        label2idx_ch = json.loads((out_dir / "label2idx_ch.json").read_text())
        dual_space = True
    else:
        label2idx_ch = json.loads((out_dir / "label2idx.json").read_text())
        label2idx_neur = label2idx_ch   # legacy: shared
        dual_space = False
    n_classes_neur = len(label2idx_neur)
    n_classes_ch = len(label2idx_ch)
    idx2label_neur = {v: k for k, v in label2idx_neur.items()}
    idx2label_ch   = {v: k for k, v in label2idx_ch.items()}
    class_names_neur = [idx2label_neur[i] for i in range(n_classes_neur)]
    class_names_ch   = [idx2label_ch[i]   for i in range(n_classes_ch)]
    print(f"{'dual' if dual_space else 'single'} label space: "
          f"neur={n_classes_neur} ({class_names_neur})  "
          f"ch={n_classes_ch} ({class_names_ch})")

    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    feature_cols = _default_feature_cols()
    stats = np.load(out_dir / "channel_feat_stats.npz", allow_pickle=False)
    assert list(stats["feature_cols"]) == feature_cols
    feat_mean, feat_std = stats["mean"], stats["std"]

    import pandas as pd
    pqt_path = Path(args.cell_agg_dir) / "good_clusters.pqt"
    all_pids = set(pd.read_parquet(pqt_path, columns=["pid"])["pid"].unique().tolist())
    pids = [p for p in (Path(args.split_dir) / f"{args.split}.txt").read_text().split()
            if p in all_pids]
    print(f"{args.split}: {len(pids)} pids")

    if dual_space:
        # Use the void-filtering wrapper with separate label spaces
        from spike_ephys.pt_segmentation.train_probe_segmenter_dualstream import (
            CombinedDatasetDual,
        )
        ds = CombinedDatasetDual(
            pqt_path=pqt_path, npz_dir=args.npz_dir,
            stlfp_path=Path(args.cell_agg_dir) / "good_stlfp.npy",
            stpc_path=Path(args.cell_agg_dir) / "good_stpc.npy",
            label2idx_neur=label2idx_neur, label2idx_ch=label2idx_ch,
            channels_pqt=args.channels_pqt if args.use_target_loc else None,
            features_pqt=args.features_pqt,
            feature_cols=feature_cols, feature_mean=feat_mean, feature_std=feat_std,
            channels_pqt_for_real=args.channels_pqt,
            return_bregma=args.use_target_loc,
            augment=False, pids=pids,
        )
    else:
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

    planes = [int(x) for x in args.planes.split(",")]
    nsamples = [int(x) for x in args.nsample.split(",")]
    model = _build_model(args, n_classes_neur, n_classes_ch,
                         feature_cols, planes, nsamples, device)
    ckpt = torch.load(out_dir / args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    epoch = ckpt.get("epoch", -1)
    print(f"Loaded {args.ckpt}: epoch={epoch+1}  kind={args.model_kind}")

    # Confusion matrices: rows=true, cols=pred (per-head dims can differ)
    neur_cm = np.zeros((n_classes_neur, n_classes_neur), dtype=np.int64)
    ch_cm   = np.zeros((n_classes_ch,   n_classes_ch),   dtype=np.int64)
    model.eval()
    n_skipped = 0
    with torch.no_grad():
        for batch in loader:
            ch_pos, ch_feats, ch_soft = batch[-3], batch[-2], batch[-1]
            head = batch[:-3]
            p, wvf, acg, _, stpc, labels = head[:6]
            # optional [soft][bregma] depending on flags
            idx = 6
            if len(head) > idx:                # soft label (always present when use_soft_labels=True)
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

            if args.model_kind == "probesegmenter":
                nl, cl = model(p, wvf=wvf, acg=acg, stpc=stpc,
                               channel_pos=ch_pos, channel_feats=ch_feats,
                               target_loc=bregma)
            else:
                nl, cl = model(p, wvf=wvf, acg=acg, stpc=stpc,
                               channel_pos=ch_pos, channel_feats=ch_feats,
                               target_loc=bregma)

            n_pred = nl.argmax(-1).cpu().numpy()
            n_tgt  = labels.cpu().numpy()
            c_pred = cl.argmax(-1).cpu().numpy()
            c_tgt  = ch_soft.argmax(-1).cpu().numpy()
            # If dual label space (neuron head is 11d but labels live in 12d
            # channel space), drop void-labeled neurons from the confusion mat.
            if dual_space and n_classes_neur != n_classes_ch and "void" in class_names_ch:
                void_idx = class_names_ch.index("void")
                m = n_tgt != void_idx
                n_pred = n_pred[m]; n_tgt = n_tgt[m]
            np.add.at(neur_cm, (n_tgt, n_pred), 1)
            np.add.at(ch_cm,   (c_tgt, c_pred), 1)

    if n_skipped:
        print(f"  [skipped {n_skipped} probes with <4 valid points]")
    print(f"Neuron total: {neur_cm.sum():,}    Channel total: {ch_cm.sum():,}")

    # Save raw — filename based on ckpt name so we don't clobber best/last
    suffix = Path(args.ckpt).stem   # "best_model" or "last_model"
    cm_npz = out_dir / f"confusion_{suffix}.npz"
    np.savez(cm_npz,
             neur_cm=neur_cm, ch_cm=ch_cm,
             label_names_neur=np.array(class_names_neur),
             label_names_ch=np.array(class_names_ch))
    print(f"  → {cm_npz}")

    # Compute and save macro F1/mIoU summaries (overall + brain-only)
    def _agg(cm, names, exclude_idx=None):
        n = cm.shape[0]
        keep = [i for i in range(n) if i != exclude_idx]
        tp = np.diag(cm).astype(np.float64)
        fp = cm.sum(0) - tp
        fn = cm.sum(1) - tp
        iou = tp / (tp + fp + fn + 1e-8)
        f1 = 2 * tp / (2 * tp + fp + fn + 1e-8)
        sup = cm.sum(1)
        present = [i for i in keep if sup[i] > 0]
        return (float(np.mean(iou[present])) if present else 0.0,
                float(np.mean(f1[present])) if present else 0.0,
                {names[i]: {"iou": float(iou[i]), "f1": float(f1[i]),
                            "support": int(sup[i])} for i in range(n)})
    n_root_idx = class_names_neur.index("root") if "root" in class_names_neur else None
    c_root_idx = class_names_ch.index("root")   if "root" in class_names_ch   else None
    n_all_miou, n_all_f1, n_per = _agg(neur_cm, class_names_neur, None)
    c_all_miou, c_all_f1, c_per = _agg(ch_cm,   class_names_ch,   None)
    n_b10_miou, n_b10_f1, _ = _agg(neur_cm, class_names_neur, n_root_idx)
    c_b10_miou, c_b10_f1, _ = _agg(ch_cm,   class_names_ch,   c_root_idx)
    payload = {
        "ckpt": args.ckpt,
        "neur": {"all_miou": n_all_miou, "all_f1": n_all_f1,
                 "brain10_miou": n_b10_miou, "brain10_f1": n_b10_f1,
                 "per_class": n_per},
        "ch":   {"all_miou": c_all_miou, "all_f1": c_all_f1,
                 "brain10_miou": c_b10_miou, "brain10_f1": c_b10_f1,
                 "per_class": c_per},
    }
    json_path = out_dir / f"test_metrics_{suffix}.json"
    json_path.write_text(json.dumps(payload, indent=2))
    print(f"  → {json_path}")
    print(f"  NEUR  all  mIoU={n_all_miou:.4f} F1={n_all_f1:.4f}   "
          f"brain-10 mIoU={n_b10_miou:.4f} F1={n_b10_f1:.4f}")
    print(f"  CH    all  mIoU={c_all_miou:.4f} F1={c_all_f1:.4f}   "
          f"brain-10 mIoU={c_b10_miou:.4f} F1={c_b10_f1:.4f}")

    # Plot row-normalized heatmaps (true → distribution over predictions)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def _row_norm(cm):
            row_sum = cm.sum(axis=1, keepdims=True)
            row_sum = np.where(row_sum == 0, 1, row_sum)
            return cm / row_sum

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        for ax, cm, names, title in [
            (axes[0], neur_cm, class_names_neur, "Neurons"),
            (axes[1], ch_cm,   class_names_ch,   "Channels"),
        ]:
            n = len(names)
            total = int(cm.sum())
            im = ax.imshow(_row_norm(cm), vmin=0, vmax=1, cmap="Blues")
            ax.set_xticks(range(n)); ax.set_yticks(range(n))
            ax.set_xticklabels(names, rotation=60, ha="right", fontsize=8)
            ax.set_yticklabels(names, fontsize=8)
            ax.set_ylabel("true"); ax.set_xlabel("pred")
            ax.set_title(f"{title}  (n={total:,})")
            cm_n = _row_norm(cm)
            for i in range(n):
                for j in range(n):
                    v = cm_n[i, j]
                    if v >= 0.01:
                        ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                                color="white" if v > 0.5 else "black", fontsize=6)
            plt.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(f"{out_dir.name}  ({args.model_kind}, {args.split} split)", fontsize=10)
        plt.tight_layout()
        png = out_dir / f"confusion_{suffix}.png"
        plt.savefig(png, dpi=140, bbox_inches="tight")
        print(f"  → {png}")
    except Exception as e:
        print(f"plot failed: {e}")


if __name__ == "__main__":
    main()
