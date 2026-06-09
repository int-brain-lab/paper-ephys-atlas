"""
Training script for NeuronMLP baseline (per-neuron, no spatial context).

Usage:
    python train_mlp.py --npz_dir /path/to/npz --out_dir /path/to/run --split_dir /path/to/splits
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from spike_ephys.pt_segmentation.dataset import (
    RealProbeDataset, SimulatedProbeDataset, MixedDataset,
    build_label_mapping, has_valid_waveforms, acronym_to_cosmos_idx,
)
from spike_ephys.pt_segmentation.mlp_model import NeuronMLP
from spike_ephys.pt_segmentation.train import (
    collate_single, intersection_and_union, soft_cross_entropy,
)


# ─────────────────────────────────────────────────────────────────────────────
# One-epoch train / eval
# ─────────────────────────────────────────────────────────────────────────────

def run_epoch(model, loader, criterion, optimiser, device, n_classes,
              use_soft_labels=False, class_weights=None):
    is_train = optimiser is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = total_seen = n_valid = n_skipped = 0
    inter_sum = np.zeros(n_classes)
    union_sum = np.zeros(n_classes)
    pred_sum  = np.zeros(n_classes)
    tgt_sum   = np.zeros(n_classes)

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for batch in loader:
            p, wvf, acg, labels = batch[0], batch[1], batch[2], batch[3]
            soft_targets = batch[4] if use_soft_labels and len(batch) > 4 else None

            if p.shape[0] < 4:
                n_skipped += 1
                continue

            p      = p.to(device)
            wvf    = wvf.to(device)
            acg    = acg.to(device)
            labels = labels.to(device)

            try:
                logits = model(p, wvf, acg)
                if soft_targets is not None:
                    soft_targets = soft_targets.to(device)
                    loss = soft_cross_entropy(logits, soft_targets, class_weights)
                else:
                    loss = criterion(logits, labels)
            except RuntimeError as e:
                n_skipped += 1
                if is_train:
                    optimiser.zero_grad()
                print(f"  [skip] {e}")
                continue

            if is_train:
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimiser.step()

            pred = logits.argmax(dim=-1)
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

    if n_skipped:
        print(f"  [skipped {n_skipped} batches]")

    iou_per_class = inter_sum / (union_sum + 1e-8)
    miou = float(np.nanmean(iou_per_class[union_sum > 0]))

    precision = inter_sum / (pred_sum + 1e-8)
    recall    = inter_sum / (tgt_sum + 1e-8)
    f1_per_class = 2 * precision * recall / (precision + recall + 1e-8)
    present = tgt_sum > 0
    macro_f1 = float(np.mean(f1_per_class[present])) if present.any() else 0.0

    acc  = total_correct / max(total_seen, 1)
    loss_avg = total_loss / max(n_valid, 1)
    return {"loss": loss_avg, "acc": acc, "miou": miou, "macro_f1": macro_f1}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--npz_dir",  default="/mnt/home/hyu10/ceph/ephys-atlas/wvf_3dacg")
    p.add_argument("--out_dir",  default="/tmp/mlp_baseline_run")
    p.add_argument("--split_dir", default=None)
    p.add_argument("--epochs",   type=int,   default=200)
    p.add_argument("--lr",       type=float, default=1e-3)
    p.add_argument("--wd",       type=float, default=1e-4)
    p.add_argument("--p_sim",    type=float, default=0.5)
    p.add_argument("--sim_r_mm", type=float, default=0.5)
    p.add_argument("--n_sim",    type=int,   default=2000)
    p.add_argument("--seed",     type=int,   default=42)
    p.add_argument("--device",   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--use_soft_labels", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    # ── Label mapping ────────────────────────────────────────────────────
    label_path = out_dir / "label2idx.json"
    if label_path.exists():
        label2idx = json.loads(label_path.read_text())
        print(f"Loaded {len(label2idx)} Cosmos labels from {label_path}")
    else:
        print("Building Cosmos label mapping …")
        label2idx = build_label_mapping(args.npz_dir)
        label_path.write_text(json.dumps(label2idx, indent=2))
        print(f"  {len(label2idx)} regions → {label_path}")
    n_classes = len(label2idx)

    # ── Datasets ─────────────────────────────────────────────────────────
    all_npz_raw = sorted(Path(args.npz_dir).glob("*_wvf_3dacg.npz"))
    all_npz = [f for f in all_npz_raw if has_valid_waveforms(f)]
    print(f"Valid probes: {len(all_npz)}/{len(all_npz_raw)}")

    if args.split_dir:
        split_dir = Path(args.split_dir)
        pid_to_npz = {f.stem.replace("_wvf_3dacg", ""): f for f in all_npz}
        def _load_split(name):
            pids = (split_dir / f"{name}.txt").read_text().split()
            files = [pid_to_npz[p] for p in pids if p in pid_to_npz]
            print(f"  {name}: {len(files)}/{len(pids)} PIDs have valid NPZ")
            return files
        train_npz = _load_split("train")
        val_npz   = _load_split("val")
    else:
        n_val   = max(1, int(len(all_npz) * 0.2))
        rng     = np.random.default_rng(args.seed)
        val_idx = set(rng.choice(len(all_npz), n_val, replace=False).tolist())
        train_npz = [f for i, f in enumerate(all_npz) if i not in val_idx]
        val_npz   = [f for i, f in enumerate(all_npz) if i in val_idx]
    print(f"Split: {len(train_npz)} train / {len(val_npz)} val")

    class FilteredRealDataset(RealProbeDataset):
        def __init__(self, files, label2idx, augment, return_bregma=False):
            self.npz_files = files
            self.label2idx = label2idx
            self.augment   = augment
            self.return_bregma = return_bregma
            self.use_soft_labels = False
            self.ba = None
            # Latent lookups unused here; match RealProbeDataset defaults so
            # the inherited __getitem__ takes the raw-waveform path.
            self.lat_map = None
            self.wvf_lat_all = None
            self.acg_lat_all = None
            from iblatlas.regions import BrainRegions
            self.br = BrainRegions()

    train_real = FilteredRealDataset(train_npz, label2idx, augment=True)
    val_real   = FilteredRealDataset(val_npz,   label2idx, augment=False)

    if args.use_soft_labels:
        train_real.use_soft_labels = True
        val_real.use_soft_labels = True
        from iblatlas.atlas import AllenAtlas
        _ba = AllenAtlas(25)
        train_real.ba = _ba
        val_real.ba = _ba
        print("Soft labels enabled")

    sim_ds = SimulatedProbeDataset(args.npz_dir, label2idx,
                                   r_mm=args.sim_r_mm,
                                   n_samples=args.n_sim,
                                   augment=True,
                                   files=train_npz,
                                   use_soft_labels=args.use_soft_labels)
    train_mixed = MixedDataset(train_real, sim_ds,
                               p_sim=args.p_sim,
                               total_samples=args.n_sim)

    train_loader = DataLoader(train_mixed, batch_size=1, shuffle=True,
                              collate_fn=collate_single, num_workers=4)
    val_loader   = DataLoader(val_real, batch_size=1, shuffle=False,
                              collate_fn=collate_single, num_workers=4)

    # ── Class weights ────────────────────────────────────────────────────
    print("Computing class weights …")
    from iblatlas.regions import BrainRegions
    _br = BrainRegions()
    class_counts = np.zeros(n_classes, dtype=np.float64)
    for f in train_npz:
        d = np.load(f, allow_pickle=True)
        labs = acronym_to_cosmos_idx(d["acronym"], label2idx, _br)
        for lab in labs:
            class_counts[lab] += 1
    total_neurons = class_counts.sum()
    class_weights = total_neurons / (n_classes * np.maximum(class_counts, 1))
    class_weights = torch.from_numpy(class_weights).float().to(device)
    idx2label = {v: k for k, v in label2idx.items()}
    for i in range(n_classes):
        print(f"  {idx2label[i]:<12} {int(class_counts[i]):>7,} neurons  weight={class_weights[i]:.2f}")

    # ── Model ────────────────────────────────────────────────────────────
    model = NeuronMLP(n_classes=n_classes).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"NeuronMLP parameters: {total_params:,}")

    criterion     = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    criterion_val = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimiser = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=args.epochs)

    best_miou = 0.0

    # ── Training loop ────────────────────────────────────────────────────
    log_path = out_dir / "train_log.csv"
    log_file = open(log_path, "w")
    log_file.write("epoch,train_loss,train_acc,train_miou,train_f1,val_loss,val_acc,val_miou,val_f1,lr\n")

    for epoch in range(args.epochs):
        tr = run_epoch(model, train_loader, criterion, optimiser, device, n_classes,
                       use_soft_labels=args.use_soft_labels, class_weights=class_weights)
        va = run_epoch(model, val_loader, criterion_val, None, device, n_classes,
                       use_soft_labels=args.use_soft_labels, class_weights=class_weights)
        scheduler.step()

        lr_now = scheduler.get_last_lr()[0]
        print(f"[{epoch+1:03d}/{args.epochs}]  "
              f"train loss={tr['loss']:.4f} acc={tr['acc']:.4f} mIoU={tr['miou']:.4f} F1={tr['macro_f1']:.4f}  |  "
              f"val   loss={va['loss']:.4f} acc={va['acc']:.4f} mIoU={va['miou']:.4f} F1={va['macro_f1']:.4f}  "
              f"lr={lr_now:.2e}")
        log_file.write(f"{epoch+1},{tr['loss']:.6f},{tr['acc']:.6f},{tr['miou']:.6f},{tr['macro_f1']:.6f},"
                       f"{va['loss']:.6f},{va['acc']:.6f},{va['miou']:.6f},{va['macro_f1']:.6f},{lr_now:.2e}\n")
        log_file.flush()

        ckpt = {"epoch": epoch, "model": model.state_dict(),
                "optimiser": optimiser.state_dict(),
                "scheduler": scheduler.state_dict(),
                "best_miou": best_miou}
        torch.save(ckpt, out_dir / "last_model.pth")

        if va["miou"] > best_miou:
            best_miou = va["miou"]
            ckpt["best_miou"] = best_miou
            torch.save(ckpt, out_dir / "best_model.pth")
            print(f"  ↑ New best mIoU = {best_miou:.4f}")

    log_file.close()

    # ── Test set evaluation ──────────────────────────────────────────────
    if args.split_dir:
        test_npz = _load_split("test")
        if test_npz:
            print(f"\n{'='*60}")
            print(f"Test set evaluation ({len(test_npz)} probes)")
            print(f"{'='*60}")

            test_real = FilteredRealDataset(test_npz, label2idx, augment=False,
                                           return_bregma=True)
            if args.use_soft_labels:
                test_real.use_soft_labels = True
                test_real.ba = _ba
            test_loader = DataLoader(test_real, batch_size=1, shuffle=False,
                                     collate_fn=collate_single, num_workers=4)

            best_ckpt = torch.load(out_dir / "best_model.pth", map_location=device)
            model.load_state_dict(best_ckpt["model"])
            print(f"Loaded best model from epoch {best_ckpt['epoch']+1} (val mIoU={best_ckpt['best_miou']:.4f})")

            te = run_epoch(model, test_loader, criterion_val, None, device, n_classes,
                           use_soft_labels=args.use_soft_labels, class_weights=class_weights)
            print(f"Test: loss={te['loss']:.4f}  acc={te['acc']:.4f}  "
                  f"mIoU={te['miou']:.4f}  F1={te['macro_f1']:.4f}")

            # Per-class breakdown + per-neuron predictions
            inter_sum = np.zeros(n_classes)
            union_sum = np.zeros(n_classes)
            pred_sum  = np.zeros(n_classes)
            tgt_sum   = np.zeros(n_classes)
            all_pids, all_xyz, all_labels, all_preds, all_probs = [], [], [], [], []

            model.eval()
            with torch.no_grad():
                for probe_i, batch in enumerate(test_loader):
                    p, wvf, acg, labels = batch[0], batch[1], batch[2], batch[3]
                    bregma = batch[-1]
                    if p.shape[0] < 4:
                        continue
                    p      = p.to(device)
                    wvf    = wvf.to(device)
                    acg    = acg.to(device)
                    labels = labels.to(device)
                    try:
                        logits = model(p, wvf, acg)
                    except RuntimeError:
                        continue

                    probs = torch.softmax(logits, dim=-1)
                    pred  = logits.argmax(dim=-1)

                    inter, union, tgt_hist = intersection_and_union(
                        pred.cpu().numpy(), labels.cpu().numpy(), n_classes)
                    pred_hist = np.histogram(pred.cpu().numpy().reshape(-1),
                                             bins=np.arange(n_classes + 1))[0]
                    inter_sum += inter
                    union_sum += union
                    pred_sum  += pred_hist
                    tgt_sum   += tgt_hist

                    pid = test_npz[probe_i].stem.replace("_wvf_3dacg", "")
                    all_pids.extend([pid] * p.shape[0])
                    all_xyz.append(bregma.cpu().numpy())
                    all_labels.append(labels.cpu().numpy())
                    all_preds.append(pred.cpu().numpy())
                    all_probs.append(probs.cpu().numpy())

            iou_per_class  = inter_sum / (union_sum + 1e-8)
            prec_per_class = inter_sum / (pred_sum + 1e-8)
            rec_per_class  = inter_sum / (tgt_sum + 1e-8)
            f1_per_class   = 2 * prec_per_class * rec_per_class / (prec_per_class + rec_per_class + 1e-8)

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
            print(f"{'MACRO':<16} {te['miou']:>8.4f} {te['macro_f1']:>8.4f}")

            all_xyz    = np.concatenate(all_xyz,    axis=0)
            all_labels = np.concatenate(all_labels, axis=0)
            all_preds  = np.concatenate(all_preds,  axis=0)
            all_probs  = np.concatenate(all_probs,  axis=0)
            class_names = [idx2label.get(i, f"class_{i}") for i in range(n_classes)]

            np.savez_compressed(
                out_dir / "test_predictions.npz",
                pids=np.array(all_pids),
                xyz=all_xyz,
                true_labels=all_labels,
                pred_labels=all_preds,
                probs=all_probs,
                class_names=np.array(class_names),
            )
            print(f"Per-neuron predictions saved to {out_dir / 'test_predictions.npz'}")

            test_metrics = {
                "overall": {"loss": te["loss"], "acc": te["acc"],
                            "miou": te["miou"], "macro_f1": te["macro_f1"]},
                "per_class": test_results,
                "best_epoch": best_ckpt["epoch"] + 1,
            }
            with open(out_dir / "test_metrics.json", "w") as f:
                json.dump(test_metrics, f, indent=2)
            print(f"Test metrics saved to {out_dir / 'test_metrics.json'}")

    print(f"\nDone. Best val mIoU = {best_miou:.4f}")


if __name__ == "__main__":
    main()
