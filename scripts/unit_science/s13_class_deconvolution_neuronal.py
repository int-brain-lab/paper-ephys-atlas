"""Latent-class model of the putative cell types on the 29 neuronal MERFISH classes.

A unit at x is of transcriptomic class t with probability pi_t(x) ~ w_t m_t(x) (m: MERFISH composition
of its 200 um voxel, w_t: relative recording yield of class t), and a unit of class t is of putative
type k with probability A[t, k], so p(k | x) = sum_t pi_t(x) A[t, k]. The model is fitted to the type
posteriors of the TRAIN units on the neuronal classes (01-29): the non-neuronal classes produce no
units, so their type distributions would not be constrained by the data. Both the yields (log w, L2
penalty lam_w) and the type distributions (A logits, L2 penalty lam_a) are regularized; the pair
with the lowest validation NLL is kept. Also fits the same model with all yields fixed to 1.
"""
import json

import numpy as np
import torch

from _common import DATA, arrays, gate_nll, units

torch.manual_seed(0)
torch.set_num_threads(8)
df = units()
resp = arrays()["resp"].astype(np.float64)
loglik = np.load(DATA / "loglik.npy")
split = df.split.to_numpy()
tr, va, te = split == 0, split == 1, split == 2
K = resp.shape[1]
m_all = np.load(DATA / "m_class.npy").astype(np.float64)
all_names = np.load(DATA / "m_class_names.npy").astype(str)
neuronal = np.array([not any(s in n for s in ("Astro", "OPC-Oligo", "OEC", "Vascular", "Immune")) for n in all_names])
m = m_all[:, neuronal]
names = all_names[neuronal]
print("neuronal classes", len(names))


def fit(lam_a, lam_w, fixed_w=False, steps=1500, lr=0.05):
    T = m.shape[1]
    logm = torch.log(torch.from_numpy(m).float() + 1e-6)
    r = torch.from_numpy(resp).float()
    a_logit = torch.zeros(T, K, requires_grad=True)
    logw = torch.zeros(T, requires_grad=not fixed_w)
    params = [a_logit] + ([] if fixed_w else [logw])
    opt = torch.optim.Adam(params, lr=lr)
    trn = torch.from_numpy(tr)
    for _ in range(steps):
        opt.zero_grad()
        pi = torch.softmax(logm[trn] + logw[None], 1)
        p = pi @ torch.softmax(a_logit, 1)
        loss = -(r[trn] * torch.log(p + 1e-9)).sum(1).mean() + lam_a * (a_logit ** 2).mean() + lam_w * (logw ** 2).mean()
        loss.backward(); opt.step()
    with torch.no_grad():
        pi = torch.softmax(logm + logw[None], 1)
        A = torch.softmax(a_logit, 1)
        return (pi @ A).numpy().astype(np.float64), A.numpy(), logw.numpy()


res, best = {}, None
for lam_a in (0.003, 0.01):
    for lam_w in (0.01, 0.1, 1.0):
        gate, A, logw = fit(lam_a, lam_w)
        v = float(gate_nll(gate[va], loglik[va]).mean()); t = float(gate_nll(gate[te], loglik[te]).mean())
        res[f"lam_a={lam_a},lam_w={lam_w}"] = {"val": v, "test": t, "w_range": [float(np.exp(logw).min()), float(np.exp(logw).max())]}
        print(f"lam_a={lam_a:<5} lam_w={lam_w:<5} val {v:.4f} test {t:.4f}  w in [{np.exp(logw).min():.2f}, {np.exp(logw).max():.2f}]", flush=True)
        if best is None or v < best[0]:
            best = (v, lam_a, lam_w, gate, A, logw)
gate_f, A_f, logw_f = fit(best[1], 0.0, fixed_w=True)
vf = float(gate_nll(gate_f[va], loglik[va]).mean()); tf = float(gate_nll(gate_f[te], loglik[te]).mean())
res["fixed_w"] = {"val": vf, "test": tf}
print(f"fixed yields (lam_a={best[1]}): val {vf:.4f} test {tf:.4f}")
print(f"selected lam_a={best[1]} lam_w={best[2]} val {best[0]:.4f}")
np.savez(DATA / "deconv_class_neuronal.npz", gate=best[3].astype(np.float32), A=best[4], logw=best[5], lam_a=best[1], lam_w=best[2],
         names=names, neuronal_mask=neuronal)
(DATA / "deconv_class_neuronal_scores.json").write_text(json.dumps(res, indent=1))
