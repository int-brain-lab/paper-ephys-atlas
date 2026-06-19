"""Visualize cross-attention (channels Q ← neurons K/V) for a trained dualstream model.

Picks one probe from the eval split, runs a forward pass, and reads
`model.cross_blocks[0].attn.last_attn` to plot attention heatmaps:

  - (top) one heatmap per attention head, channels (y, sorted by depth)
          × neurons (x, sorted by depth)
  - (bottom) head-averaged attention with the channel-depth = neuron-depth
            diagonal overlaid

Output:
  <out_dir>/cross_attn_<pid>_<ckpt>.png    + .npz with raw attn + positions

Usage:
  python -m spike_ephys.pt_segmentation.viz_cross_attn \
      --out_dir /work/hdd/.../dualstream_targetloc_concat_v3b \
      --pid <pid>      [optional; defaults to the first test probe]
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
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ckpt", default="best_model.pth")
    p.add_argument("--pid", default=None, help="Specific PID; else first test probe")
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
    p.add_argument("--use_target_loc", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Detect dual label space (matches eval_confusion.py)
    if (out_dir / "label2idx_neur.json").exists() and (out_dir / "label2idx_ch.json").exists():
        label2idx_neur = json.loads((out_dir / "label2idx_neur.json").read_text())
        label2idx_ch = json.loads((out_dir / "label2idx_ch.json").read_text())
    else:
        label2idx_ch = json.loads((out_dir / "label2idx.json").read_text())
        label2idx_neur = label2idx_ch
    n_classes_neur = len(label2idx_neur)
    n_classes_ch = len(label2idx_ch)
    idx2label_neur = {v: k for k, v in label2idx_neur.items()}
    print(f"neur={n_classes_neur}, ch={n_classes_ch}")

    from iblatlas.atlas import AllenAtlas
    ba = AllenAtlas(25)

    feature_cols = _default_feature_cols()
    stats = np.load(out_dir / "channel_feat_stats.npz", allow_pickle=False)
    feat_mean, feat_std = stats["mean"], stats["std"]

    import pandas as pd
    pqt_path = Path(args.cell_agg_dir) / "good_clusters.pqt"
    all_pids = set(pd.read_parquet(pqt_path, columns=["pid"])["pid"].unique().tolist())
    pids = [p for p in (Path(args.split_dir) / f"{args.split}.txt").read_text().split()
            if p in all_pids]
    print(f"{args.split}: {len(pids)} pids")

    # Build dataset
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

    # Pick target PID
    target_pid = args.pid
    if target_pid is None or target_pid not in ds.probe_pids:
        target_pid = ds.probe_pids[0]
    idx = ds.probe_pids.index(target_pid)
    print(f"viz pid: {target_pid}  (test idx {idx})")

    # Build model
    planes = [int(x) for x in args.planes.split(",")]
    nsamples = [int(x) for x in args.nsample.split(",")]
    from spike_ephys.pt_segmentation.train_probe_segmenter_dualstream import (
        DualStreamProbeSegmenter,
    )
    model = DualStreamProbeSegmenter(
        n_classes_neur=n_classes_neur, n_classes_ch=n_classes_ch,
        n_channel_features=len(feature_cols),
        d_model=args.d_model,
        channel_layers=args.channel_layers, channel_heads=args.channel_heads,
        cross_attn_layers=args.cross_attn_layers,
        cross_attn_heads=args.cross_attn_heads,
        cross_attn_fusion=args.cross_attn_fusion,
        ca_depth_bias_sigma_um=args.ca_depth_bias_sigma_um,
        ca_depth_bias_mode=args.ca_depth_bias_mode,
        feat_dim=args.feat_dim, use_target_loc=args.use_target_loc, normalize_loc=True,
        planes=planes, nsamples=nsamples, share_planes=args.share_planes,
    ).to(device)
    ckpt = torch.load(out_dir / args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"loaded {args.ckpt} epoch={ckpt.get('epoch',-1)+1}")

    # Forward pass on the chosen probe
    batch = ds[idx]
    ch_pos, ch_feats, ch_soft = batch[-3], batch[-2], batch[-1]
    head = batch[:-3]
    p, wvf, acg, _, stpc, labels = head[:6]
    bregma = head[7] if (args.use_target_loc and len(head) > 7) else None
    print(f"  N_neur={p.shape[0]}  N_ch={ch_pos.shape[0]}")
    p = p.to(device); wvf = wvf.to(device); acg = acg.to(device); stpc = stpc.to(device)
    ch_pos = ch_pos.to(device); ch_feats = ch_feats.to(device)
    if bregma is not None:
        bregma = bregma.to(device)
    with torch.no_grad():
        nl, cl = model(p, wvf=wvf, acg=acg, stpc=stpc,
                       channel_pos=ch_pos, channel_feats=ch_feats,
                       target_loc=bregma)

    # Read cached attention from first cross-attn block
    cab = model.cross_blocks[0].attn
    attn = cab.last_attn.squeeze(0).cpu().numpy()        # (H, N_c, N_n)
    q_pos_um = cab.last_qpos.squeeze(0).cpu().numpy()   # (N_c,) — channel depth µm
    k_pos_um = cab.last_kpos.squeeze(0).cpu().numpy()   # (N_n,) — neuron depth µm
    H, N_c, N_n = attn.shape
    print(f"attn shape: H={H}  N_c={N_c}  N_n={N_n}")
    print(f"channel depth µm: [{q_pos_um.min():.1f}, {q_pos_um.max():.1f}]")
    print(f"neuron  depth µm: [{k_pos_um.min():.1f}, {k_pos_um.max():.1f}]")

    # Sort neurons by depth for cleaner plot
    nord = np.argsort(k_pos_um)
    k_pos_sorted = k_pos_um[nord]
    attn_sorted = attn[:, :, nord]   # (H, N_c, N_n)

    # Also get neuron region labels for the x-axis annotation
    neur_labels = labels.cpu().numpy()[nord]   # 12-class indices
    neur_acros = [idx2label_neur.get(int(l), f"c{l}") for l in neur_labels]

    # Save raw
    npz = out_dir / f"cross_attn_{target_pid[:8]}_{Path(args.ckpt).stem}.npz"
    np.savez(npz, attn=attn, q_pos_um=q_pos_um, k_pos_um=k_pos_um,
             neur_labels=neur_labels,
             neur_label_names=np.array(neur_acros),
             pid=target_pid)
    print(f"  → {npz}")

    # Plot
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, H, figsize=(4*H, 8), squeeze=False)
    for h in range(H):
        # Per-head heatmap
        ax = axes[0, h]
        a = attn_sorted[h]   # (N_c, N_n)
        im = ax.imshow(a, aspect="auto", origin="lower", cmap="viridis",
                       extent=[k_pos_sorted.min(), k_pos_sorted.max(),
                               q_pos_um.min(), q_pos_um.max()])
        # diagonal: channel_depth == neuron_depth
        lo = min(q_pos_um.min(), k_pos_sorted.min())
        hi = max(q_pos_um.max(), k_pos_sorted.max())
        ax.plot([lo, hi], [lo, hi], "r--", lw=0.6, alpha=0.6)
        ax.set_xlabel("neuron depth (µm)")
        ax.set_ylabel("channel depth (µm)")
        ax.set_title(f"head {h}  (max={a.max():.3f})")
        plt.colorbar(im, ax=ax, fraction=0.03)
    # Head-mean
    ax = axes[1, 0]
    a_mean = attn_sorted.mean(axis=0)
    im = ax.imshow(a_mean, aspect="auto", origin="lower", cmap="viridis",
                   extent=[k_pos_sorted.min(), k_pos_sorted.max(),
                           q_pos_um.min(), q_pos_um.max()])
    lo = min(q_pos_um.min(), k_pos_sorted.min())
    hi = max(q_pos_um.max(), k_pos_sorted.max())
    ax.plot([lo, hi], [lo, hi], "r--", lw=0.8, alpha=0.7)
    ax.set_xlabel("neuron depth (µm)"); ax.set_ylabel("channel depth (µm)")
    ax.set_title(f"head-mean attention\npid {target_pid[:8]}")
    plt.colorbar(im, ax=ax, fraction=0.03)
    # Hide other subplots in bottom row
    for h in range(1, H):
        axes[1, h].axis("off")
    fig.suptitle(f"Cross-attention (channels Q ← neurons K/V) — {args.ckpt} — pid {target_pid[:8]}",
                 fontsize=11)
    plt.tight_layout()
    png = out_dir / f"cross_attn_{target_pid[:8]}_{Path(args.ckpt).stem}.png"
    plt.savefig(png, dpi=140, bbox_inches="tight")
    print(f"  → {png}")


if __name__ == "__main__":
    main()
