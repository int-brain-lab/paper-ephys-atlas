"""Accuracy as a function of the sampling density around a test channel, for the release of _release.CHANNEL_MODEL_TAG.

Density = the number of training insertions with at least one channel within 500 µm of the test
channel (the neighbourhood the model reads).

1. Observational: the 196 test insertions' channels grouped by their density, with the predictions
   of heldout.py. Density and brain region go together here (the thalamus is dense, the
   olfactory areas sparse), so this shows where the atlas is reliable rather than the effect of
   density itself.
2. Controlled: on the test channels with at least K_MIN nearby training insertions (CONTROLLED), keep only k of
   them, chosen at random (nested in k, SEEDS draws), and remove the others from the training data
   for that channel; predict again with the released model (as it predicts: interpolated context,
   mean over four neighbour draws) and with Gaussian smoothing (the whole removed insertions are
   left out of the kernel sum). k = 0 is the model from the anatomical context alone. The same
   channels throughout, so the curve is the effect of density alone; the ceiling of these
   channels (other mice within 50 µm) is given for reference.

Run after heldout.py. Outputs (density/): observational.csv, controlled.csv, counts.npz.
"""
import time

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import KDTree

from common import (
    GROUPS,
    EVAL_DIR,
    RADIUS_UM,
    Bank,
    group_scores,
    neighbour_pools,
    predict_network,
    ablation,
    subject_of,
)

# --- user-editable settings ---------------------------------------------------------------------
OBS_BINS = ((0, 0), (1, 1), (2, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 10_000))
# (K_MIN, KS): test channels with at least K_MIN nearby training insertions, k of them kept. The second
# reaches the densest places of the training set (up to 90 insertions, around the IBL repeated site).
CONTROLLED = ((16, (0, 1, 2, 3, 4, 6, 8, 12, 16)), (64, (0, 1, 2, 4, 8, 16, 32, 64)))
SEEDS = (0, 1, 2)
CHANNEL_STEP = 2  # every second channel of the selected ones (the two sites of a row are near-identical)
SMOOTHING_UM = None  # None: the width the validation set chose in heldout.py
PARTS = ("observational", "controlled")  # either can be rerun alone
OUT = EVAL_DIR / "density"
METHODS = ["Region mean baseline", "Ridge regression", "Gaussian KDE 200 µm", "Gaussian KDE 500 µm",
           "Smoothing: multi-scale combination, fitted on validation", "Smoothing: adaptive width, chosen on validation",
           "Interpolation: molecular only",
           "Interpolation: molecular + cellular"]
# -------------------------------------------------------------------------------------------------


def nearby_insertions(bank_tree, bank_code, xyz):
    hits = bank_tree.query_radius(np.asarray(xyz, np.float64), r=RADIUS_UM * 1e-6)
    return [np.unique(bank_code[h]) for h in hits]


class BannedSmoother:
    """Gaussian kernel regression from which whole insertions can be removed per query."""

    def __init__(self, train_xyz, train_y, train_code, query_xyz, nearby, sigma_um, truncate=3.0):
        self.sigma = sigma_um * 1e-6
        tree = KDTree(np.asarray(train_xyz, np.float64))
        self.train_xyz, self.train_y, self.train_code = train_xyz, train_y, train_code
        self.tree = tree
        f = train_y.shape[1]
        n = len(query_xyz)
        self.num = np.zeros((n, f))
        self.den = np.zeros((n, f))
        self.parts = []  # per query: (codes of nearby insertions, their num [n_i, F], den [n_i, F])
        good_all = np.isfinite(train_y)
        y0 = np.nan_to_num(train_y)
        for start in range(0, n, 512):
            q = np.asarray(query_xyz[start:start + 512], np.float64)
            inds, dists = tree.query_radius(q, r=truncate * self.sigma, return_distance=True)
            for i, (ii, dd) in enumerate(zip(inds, dists), start=start):
                w = np.exp(-0.5 * (dd / self.sigma) ** 2)
                wy = y0[ii] * w[:, None]
                wg = good_all[ii] * w[:, None]
                self.num[i] = wy.sum(0)
                self.den[i] = wg.sum(0)
                codes = nearby[i]
                c = train_code[ii]
                nums = np.stack([wy[c == k].sum(0) for k in codes]) if len(codes) else np.zeros((0, f))
                dens = np.stack([wg[c == k].sum(0) for k in codes]) if len(codes) else np.zeros((0, f))
                self.parts.append((codes, nums, dens))

    def predict(self, query_xyz, kept):
        out = np.empty_like(self.num, dtype=np.float32)
        for i, (codes, nums, dens) in enumerate(self.parts):
            ban = ~np.isin(codes, kept[i])
            num = self.num[i] - nums[ban].sum(0)
            den = self.den[i] - dens[ban].sum(0)
            ok = den > 1e-9
            out[i] = np.where(ok, num / np.where(ok, den, 1.0), np.nan)
            if not ok.all():
                # Nothing left within the kernel: the nearest channel of an insertion still there.
                banned = set(codes[ban].tolist())
                _, order = self.tree.query(np.asarray(query_xyz[i:i + 1], np.float64), k=4096)
                for j in order[0]:
                    if self.train_code[j] not in banned:
                        out[i] = np.where(ok, out[i], self.train_y[j])
                        break
        return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    a = dict(np.load(EVAL_DIR / "heldout" / "arrays.npz", allow_pickle=True))
    preds = dict(np.load(EVAL_DIR / "heldout" / "predictions.npz", allow_pickle=True))
    test_xyz, test_y, test_pid = a["test_xyz"], a["test_y"], a["test_pid"].astype(str)
    train_xyz, train_y, train_pid = a["train_xyz"], a["train_y"], a["train_pid"].astype(str)
    smoothing = pd.read_csv(EVAL_DIR / "heldout" / "smoothing.csv")
    sigma = SMOOTHING_UM or int(smoothing.loc[smoothing.all_val.idxmax(), "sigma_um"])
    print(f"[smoothing] width chosen on validation: {sigma} µm", flush=True)

    cfg = ablation.Config()
    release, *_ = ablation._resolve_verified_release(cfg)
    wrapper, device = release.wrapper, cfg.device
    b = wrapper._neighbor_bank()
    bank = Bank(b["xyz"], b["feat"], b["pid"])
    codes = {p: i for i, p in enumerate(np.unique(np.concatenate([bank.pid, train_pid])))}
    bank_code = np.array([codes[p] for p in bank.pid])
    train_code = np.array([codes[p] for p in train_pid])
    e_mean = wrapper.model.e_mean.detach().cpu().numpy()
    e_std = wrapper.model.e_std.detach().cpu().numpy()
    model = wrapper.model.to(device).eval()
    print(f"[bank] {len(bank.pid)} channels of {len(np.unique(bank.pid))} insertions; training arrays "
          f"{len(train_pid)} channels", flush=True)

    # Sanity: without removal, this path reproduces the release's own predictions.
    check = np.arange(0, len(test_xyz), 50)
    ctx = wrapper._standardised_context(test_xyz[check], trilinear=True)
    mine = predict_network(model, ctx, test_xyz[check], bank, e_mean, e_std, device)
    ref = wrapper.predict_xyz(test_xyz[check])
    print(f"[check] max |difference| to the release's predict_xyz: {np.nanmax(np.abs(mine - ref)):.2e}", flush=True)

    # ----- 1. observational -----
    bank_tree = KDTree(np.asarray(bank.xyz, np.float64))
    nearby = nearby_insertions(bank_tree, bank_code, test_xyz)
    n_ins = np.array([len(x) for x in nearby])
    np.savez(OUT / "counts.npz", n_insertions=n_ins)
    print("[density] test channels by nearby training insertions: "
          + ", ".join(f"{q}%: {np.percentile(n_ins, q):.0f}" for q in (10, 25, 50, 75, 90, 99, 100)), flush=True)
    var_all = np.nanvar(test_y, axis=0)
    rows = []
    for lo, hi in OBS_BINS if "observational" in PARTS else ():
        m = (n_ins >= lo) & (n_ins <= hi)
        if m.sum() < 200:
            continue
        for method in METHODS:
            err = np.nanmean((test_y[m] - preds[method][m]) ** 2, axis=0)
            rows.append({"from": lo, "to": hi, "channels": int(m.sum()), "insertions": len(np.unique(test_pid[m])),
                         "method": method, **{f"r2_{k}": v for k, v in group_scores(ablation.r2_per_feature(test_y[m], preds[method][m])).items()},
                         **{f"skill_{k}": v for k, v in group_scores(1 - err / var_all).items()}})
    obs = pd.DataFrame(rows)
    if len(obs):
        obs.to_csv(OUT / "observational.csv", index=False)
        print(obs[["from", "to", "channels", "insertions", "method", "r2_all", "skill_all"]].round(3).to_string(index=False), flush=True)

    # ----- 2. controlled -----
    all_rows = []
    for K_MIN, KS in CONTROLLED if "controlled" in PARTS else ():
        sel = np.flatnonzero(n_ins >= K_MIN)[::CHANNEL_STEP]
        q_xyz, q_y, q_pid = test_xyz[sel], test_y[sel], test_pid[sel]
        q_nearby = [nearby[i] for i in sel]
        print(f"[controlled] {len(sel)} test channels of {len(np.unique(q_pid))} insertions with >= {K_MIN} "
              f"nearby training insertions", flush=True)
        t = time.time()
        smoothers = {s: BannedSmoother(train_xyz, train_y, train_code, q_xyz, q_nearby, s) for s in sorted({200, sigma})}
        print(f"[controlled] kernel sums in {time.time() - t:.0f} s", flush=True)
        q_ctx = wrapper._standardised_context(q_xyz, trilinear=True)

        # Ceiling of these channels: training channels of other mice within 50 µm.
        tree = KDTree(np.asarray(train_xyz, np.float64))
        subj_q, subj_t = subject_of(q_pid), subject_of(train_pid)
        hits = tree.query_radius(np.asarray(q_xyz, np.float64), r=50e-6)
        half = np.full(q_y.shape, np.nan)
        for i, h in enumerate(hits):
            h = h[subj_t[h] != subj_q[i]][:30]
            if h.size:
                half[i] = 0.5 * np.nanmean((train_y[h] - q_y[i]) ** 2, axis=0)
        has = np.isfinite(half).all(1)
        ceiling = 1 - np.nanmean(half[has], axis=0) / np.nanvar(q_y[has], axis=0)

        rows = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            order = [rng.permutation(x) for x in q_nearby]
            for k in KS:
                kept = [o[:k] for o in order]
                names = np.asarray(list(codes))
                banned = [set(names[np.setdiff1d(x, kk)].tolist()) for x, kk in zip(q_nearby, kept)]
                pool = neighbour_pools(bank, q_xyz, banned=banned)
                got = {"Interpolation: molecular + cellular": predict_network(model, q_ctx, q_xyz, bank, e_mean, e_std, device, pool=pool)}
                for s, sm in smoothers.items():
                    got[f"Gaussian KDE {s} µm"] = sm.predict(q_xyz, kept)
                for method, p in got.items():
                    r2 = ablation.r2_per_feature(q_y, p)
                    r2_has = ablation.r2_per_feature(q_y[has], p[has])
                    rows.append({"seed": seed, "k": k, "method": method, "channels": len(sel),
                                 **{f"r2_{g}": v for g, v in group_scores(r2).items()},
                                 **{f"r2_ceilingset_{g}": v for g, v in group_scores(r2_has).items()}})
                print(f"[controlled] seed {seed} k {k}: model {np.mean(ablation.r2_per_feature(q_y, got['Interpolation: molecular + cellular'])):.3f} "
                      f"smoothing {sigma} µm {np.mean(ablation.r2_per_feature(q_y, got[f'Gaussian KDE {sigma} µm'])):.3f}", flush=True)
                torch.cuda.empty_cache()
        for method in ("Region mean baseline", "Ridge regression", "Interpolation: molecular + cellular"):
            p = preds[method][sel]
            rows.append({"seed": -1, "k": -1, "method": f"{method} (all neighbours)", "channels": len(sel),
                         **{f"r2_{g}": v for g, v in group_scores(ablation.r2_per_feature(q_y, p)).items()},
                         **{f"r2_ceilingset_{g}": v for g, v in group_scores(ablation.r2_per_feature(q_y[has], p[has])).items()}})
        rows.append({"seed": -1, "k": -1, "method": "Ceiling (other mice within 50 µm)", "channels": int(has.sum()),
                     **{f"r2_ceilingset_{g}": v for g, v in group_scores(ceiling).items()}})
        for r in rows:
            r["k_min"] = K_MIN
        all_rows += rows
        ctrl = pd.DataFrame(rows)
        pd.DataFrame(all_rows).to_csv(OUT / "controlled.csv", index=False)
        summary = ctrl[ctrl.seed >= 0].groupby(["method", "k"])[[f"r2_{g}" for g in ("all",) + GROUPS]].agg(["mean", "min", "max"])
        print(summary.round(3).to_string(), flush=True)
        print(ctrl[ctrl.seed < 0].round(3).to_string(index=False), flush=True)




if __name__ == "__main__":
    main()
