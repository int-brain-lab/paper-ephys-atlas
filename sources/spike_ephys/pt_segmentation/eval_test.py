"""
Standalone test-set evaluation for a trained NeuronSegmenter checkpoint.

Loads best_model.pth, runs inference on test probes, prints per-class metrics,
and saves:
  - test_metrics.json   (per-class IoU, F1, precision, recall)
  - test_predictions.npz (per-neuron: pid, xyz, true label, pred label, probs)

Usage:
    python eval_test.py \
        --npz_dir   /path/to/wvf_3dacg \
        --run_dir   /path/to/pt_seg_runs/run_008 \
        --split_dir /path/to/train_val_test_split
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from spike_ephys.pt_segmentation.dataset import (
    RealProbeDataset, CellAggregateDataset,
    build_label_mapping, has_valid_waveforms, acronym_to_cosmos_idx,
    bregma_to_soft_labels,
)
from spike_ephys.pt_segmentation.model import NeuronSegmenter
from spike_ephys.pt_segmentation.train import intersection_and_union, collate_single, soft_cross_entropy


def main():
    parser = argparse.ArgumentParser(description="Evaluate NeuronSegmenter on test set")
    parser.add_argument("--npz_dir", default=None)
    parser.add_argument("--run_dir", required=True, help="Run output directory (contains best_model.pth)")
    parser.add_argument("--split_dir", required=True, help="Dir with test.txt PID list")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--use_soft_labels", action="store_true",
                        help="Use atlas soft probability labels for loss computation")
    parser.add_argument("--feature_type", default="wvf_acg",
                        choices=["wvf_acg", "stlfp", "stpc"],
                        help="Input feature type (default: wvf_acg)")
    parser.add_argument("--cell_agg_dir", default=None,
                        help="Path to cell_aggregates dir (required for stlfp/stpc)")
    args = parser.parse_args()
    use_cell_agg = args.feature_type in ("stlfp", "stpc")
    if use_cell_agg and args.cell_agg_dir is None:
        parser.error("--cell_agg_dir required for stlfp/stpc feature_type")
    if not use_cell_agg and args.npz_dir is None:
        parser.error("--npz_dir required for wvf_acg feature_type")

    run_dir   = Path(args.run_dir)
    split_dir = Path(args.split_dir)
    device    = torch.device(args.device)

    # ── Label mapping ─────────────────────────────────────────────────────
    label_path = run_dir / "label2idx.json"
    label2idx = json.loads(label_path.read_text())
    idx2label = {v: k for k, v in label2idx.items()}
    n_classes = len(label2idx)
    print(f"{n_classes} classes loaded from {label_path}")

    # ── Test probes ───────────────────────────────────────────────────────
    test_pids_raw = (split_dir / "test.txt").read_text().split()

    from iblatlas.regions import BrainRegions
    _br = BrainRegions()

    if use_cell_agg:
        agg_dir = Path(args.cell_agg_dir)
        pqt_path = agg_dir / "good_clusters.pqt"
        feat_file = agg_dir / f"good_{args.feature_type}.npy"
        test_ds = CellAggregateDataset(
            pqt_path, feat_file, args.feature_type, label2idx,
            augment=False, return_bregma=True, pids=test_pids_raw)
        test_npz = None
        print(f"Test probes: {len(test_ds)} ({args.feature_type})")
    else:
        all_npz = sorted(Path(args.npz_dir).glob("*_wvf_3dacg.npz"))
        all_npz = [f for f in all_npz if has_valid_waveforms(f)]
        pid_to_npz = {f.stem.replace("_wvf_3dacg", ""): f for f in all_npz}
        test_npz = [pid_to_npz[p] for p in test_pids_raw if p in pid_to_npz]
        print(f"Test probes: {len(test_npz)}/{len(test_pids_raw)} have valid NPZ")

        # If the trained model's label2idx excludes "root", drop root neurons
        # from the test set too (they were never seen at training time and the
        # default 0-fallback would silently mislabel them).
        drop_root = "root" not in label2idx
        if drop_root:
            print("label2idx has no 'root' → dropping root neurons from test set")

        class FilteredRealDataset(RealProbeDataset):
            def __init__(self, files, label2idx, return_bregma=False,
                         use_soft_labels=False, drop_root=False):
                self.npz_files = files
                self.label2idx = label2idx
                self.augment   = False
                self.return_bregma = return_bregma
                self.use_soft_labels = use_soft_labels
                self.merfish_level = None
                self.merfish_pca = None
                # Latent lookups unused here; match RealProbeDataset defaults so
                # the inherited __getitem__ takes the raw-waveform path.
                self.lat_map = None
                self.wvf_lat_all = None
                self.acg_lat_all = None
                self.multichan_wvf = False
                self.br = _br
                self.ba = None
                self.target_loc = None
                self.channel_features = None
                self.n_channel_features = 0
                self.drop_root = drop_root
                if use_soft_labels:
                    from iblatlas.atlas import AllenAtlas
                    self.ba = AllenAtlas(25)

        test_ds = FilteredRealDataset(test_npz, label2idx, return_bregma=True,
                                      use_soft_labels=args.use_soft_labels,
                                      drop_root=drop_root)

    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False,
                             collate_fn=collate_single, num_workers=4)

    # ── Model ─────────────────────────────────────────────────────────────
    model = NeuronSegmenter(n_classes=n_classes,
                            feature_type=args.feature_type).to(device)
    ckpt_path = run_dir / "best_model.pth"
    ckpt = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    best_epoch = ckpt["epoch"] + 1
    best_miou  = ckpt.get("best_miou", 0.0)
    print(f"Loaded best model from epoch {best_epoch} (val mIoU={best_miou:.4f})")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Compute class weights if using soft labels
    eval_class_weights = None
    if args.use_soft_labels:
        class_counts = np.zeros(n_classes, dtype=np.float64)
        for f in test_npz:
            d = np.load(f, allow_pickle=True)
            labs = acronym_to_cosmos_idx(d["acronym"], label2idx, _br)
            for lab in labs:
                class_counts[lab] += 1
        total_neurons = class_counts.sum()
        cw = total_neurons / (n_classes * np.maximum(class_counts, 1))
        eval_class_weights = torch.from_numpy(cw).float().to(device)

    # ── Inference ─────────────────────────────────────────────────────────
    model.eval()
    total_loss = 0.0
    total_correct = total_seen = n_valid = 0
    inter_sum = np.zeros(n_classes)
    union_sum = np.zeros(n_classes)
    pred_sum  = np.zeros(n_classes)
    tgt_sum   = np.zeros(n_classes)

    all_pids   = []
    all_xyz    = []
    all_labels = []
    all_preds  = []
    all_probs  = []

    with torch.no_grad():
        for probe_i, batch in enumerate(test_loader):
            if use_cell_agg:
                p, signal_1d, labels = batch[0], batch[1], batch[2]
                wvf = acg = None
                soft_targets = None
                bregma = batch[-1]
            else:
                p, wvf, acg, labels = batch[0], batch[1], batch[2], batch[3]
                signal_1d = None
                bregma = batch[-1]
                soft_targets = batch[4] if args.use_soft_labels and len(batch) > 5 else None

            if p.shape[0] < 4:
                print(f"  [skip] probe {probe_i}: only {p.shape[0]} neurons")
                continue

            p      = p.to(device)
            labels = labels.to(device)
            if wvf is not None:
                wvf = wvf.to(device)
            if acg is not None:
                acg = acg.to(device)
            if signal_1d is not None:
                signal_1d = signal_1d.to(device)

            try:
                out = model(p, wvf=wvf, acg=acg, signal_1d=signal_1d)
                logits = out[0] if isinstance(out, tuple) else out
                if soft_targets is not None:
                    soft_targets = soft_targets.to(device)
                    loss = soft_cross_entropy(logits, soft_targets, eval_class_weights)
                else:
                    loss = criterion(logits, labels)
            except RuntimeError as e:
                print(f"  [skip] probe {probe_i}: {e}")
                continue

            probs = torch.softmax(logits, dim=-1)
            pred  = logits.argmax(dim=-1)

            total_correct += (pred == labels).sum().item()
            total_seen    += labels.numel()
            total_loss    += loss.item()
            n_valid       += 1

            inter, union, tgt_hist = intersection_and_union(
                pred.cpu().numpy(), labels.cpu().numpy(), n_classes)
            pred_hist = np.histogram(pred.cpu().numpy().reshape(-1),
                                     bins=np.arange(n_classes + 1))[0]
            inter_sum += inter
            union_sum += union
            pred_sum  += pred_hist
            tgt_sum   += tgt_hist

            if use_cell_agg:
                pid = test_ds.probe_pids[probe_i]
            else:
                pid = test_npz[probe_i].stem.replace("_wvf_3dacg", "")
            n_neurons = p.shape[0]
            all_pids.extend([pid] * n_neurons)
            all_xyz.append(bregma.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_preds.append(pred.cpu().numpy())
            all_probs.append(probs.cpu().numpy())

    # ── Metrics ───────────────────────────────────────────────────────────
    acc  = total_correct / max(total_seen, 1)
    loss_avg = total_loss / max(n_valid, 1)

    iou_per_class  = inter_sum / (union_sum + 1e-8)
    prec_per_class = inter_sum / (pred_sum + 1e-8)
    rec_per_class  = inter_sum / (tgt_sum + 1e-8)
    f1_per_class   = 2 * prec_per_class * rec_per_class / (prec_per_class + rec_per_class + 1e-8)

    present = tgt_sum > 0
    miou     = float(np.mean(iou_per_class[present]))
    macro_f1 = float(np.mean(f1_per_class[present]))

    print(f"\n{'='*62}")
    print(f"Test Results ({n_valid} probes, {total_seen} neurons)")
    print(f"{'='*62}")
    print(f"Loss: {loss_avg:.4f}  Acc: {acc:.4f}  mIoU: {miou:.4f}  F1: {macro_f1:.4f}")

    print(f"\n{'Region':<16} {'IoU':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'Support':>10}")
    print("-" * 62)
    test_results = {}
    for i in range(n_classes):
        name = idx2label.get(i, f"class_{i}")
        support = int(tgt_sum[i])
        if support > 0:
            print(f"{name:<16} {iou_per_class[i]:>8.4f} {f1_per_class[i]:>8.4f} "
                  f"{prec_per_class[i]:>8.4f} {rec_per_class[i]:>8.4f} {support:>10,}")
        test_results[name] = {
            "iou": float(iou_per_class[i]),
            "f1": float(f1_per_class[i]),
            "precision": float(prec_per_class[i]),
            "recall": float(rec_per_class[i]),
            "support": support,
        }
    print("-" * 62)
    print(f"{'MACRO':<16} {miou:>8.4f} {macro_f1:>8.4f}")

    # ── Save per-neuron predictions ───────────────────────────────────────
    all_xyz    = np.concatenate(all_xyz,    axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    all_preds  = np.concatenate(all_preds,  axis=0)
    all_probs  = np.concatenate(all_probs,  axis=0)
    class_names = [idx2label.get(i, f"class_{i}") for i in range(n_classes)]

    npz_path = run_dir / "test_predictions.npz"
    np.savez_compressed(
        npz_path,
        pids=np.array(all_pids),
        xyz=all_xyz,
        true_labels=all_labels,
        pred_labels=all_preds,
        probs=all_probs,
        class_names=np.array(class_names),
    )
    print(f"\nPer-neuron predictions saved to {npz_path}")
    print(f"  Shape: {all_probs.shape[0]} neurons, {n_classes} classes")

    # ── Save test metrics JSON ────────────────────────────────────────────
    test_metrics = {
        "overall": {"loss": loss_avg, "acc": acc, "miou": miou, "macro_f1": macro_f1},
        "per_class": test_results,
        "best_epoch": best_epoch,
        "n_probes": n_valid,
        "n_neurons": total_seen,
    }
    json_path = run_dir / "test_metrics.json"
    with open(json_path, "w") as f:
        json.dump(test_metrics, f, indent=2)
    print(f"Test metrics saved to {json_path}")


if __name__ == "__main__":
    main()
