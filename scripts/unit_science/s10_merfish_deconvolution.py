"""Latent-class deconvolution of electrophysiological components onto MERFISH cell types.

Each recorded unit at x is of a transcriptomic type t with probability pi_t(x) ~ w_t m_t(x)
(m: MERFISH composition of the 200 um voxel, w_t: relative recording yield of type t), and a unit
of type t falls in electrophysiological GMM component k with probability A[t, k]. Then
p(k | x) = sum_t pi_t(x) A[t, k], a gate that is linear in the cell-type composition.
Subclass parameters are shrunk toward their class (hierarchical L2).
"""
import json
import sys

import numpy as np
import torch

from _common import DATA, arrays, component_loglik, composition_at, gate_nll, units

torch.manual_seed(0)
df = units()
arr = arrays()
resp = arr["resp"].astype(np.float64)
split = df.split.to_numpy()
K = resp.shape[1]
xyz = df[["x", "y", "z"]].to_numpy()

ll_path = DATA / "loglik.npy"
if ll_path.exists():
    loglik = np.load(ll_path)
else:
    loglik = component_loglik(arr["z_scaled"])
    np.save(ll_path, loglik)

m_cls, tab_cls = composition_at(xyz, "class")
m_sub, tab_sub = composition_at(xyz, "subclass")
parent = np.array([list(tab_cls["name"]).index(c) for c in tab_sub["class"]])
np.save(DATA / "m_class.npy", m_cls.astype(np.float32))
np.save(DATA / "m_subclass.npy", m_sub.astype(np.float32))

tr, va, te = split == 0, split == 1, split == 2
results = {}


def score(name, gate):
    results[name] = {s: float(gate_nll(gate[mask], loglik[mask]).mean()) for s, mask in
                     (("train", tr), ("val", va), ("test", te))}
    print(f"{name:28s} " + " ".join(f"{s} {v:.4f}" for s, v in results[name].items()), flush=True)


glob = resp[tr].mean(0)
score("global", np.tile(glob, (len(df), 1)))
for reg in ("cosmos_id", "beryl_id"):
    ids = df[reg].to_numpy()
    best = None
    for alpha in (1, 3, 10, 30, 100):
        tab = {}
        for r in np.unique(ids):
            sel = tr & (ids == r)
            tab[r] = (resp[sel].sum(0) + alpha * glob) / (sel.sum() + alpha)
        gate = np.stack([tab[r] for r in ids])
        v = gate_nll(gate[va], loglik[va]).mean()
        if best is None or v < best[0]:
            best = (v, alpha, gate)
    score(f"{reg.split('_')[0]} (alpha={best[1]})", best[2])
score("neural gate (released)", arr["gamma"].astype(np.float64))


def fit_deconv(m, parent=None, n_parent=None, lam=1.0, lam_w=1e-3, steps=1500, lr=0.05):
    T = m.shape[1]
    logm = torch.log(torch.from_numpy(m).float() + 1e-6)
    r = torch.from_numpy(resp).float()
    trn = torch.from_numpy(tr)
    if parent is None:
        a_logit = torch.zeros(T, K, requires_grad=True)
        logw = torch.zeros(T, requires_grad=True)
        params = [a_logit, logw]
    else:
        pa = torch.from_numpy(parent).long()
        a_par = torch.zeros(n_parent, K, requires_grad=True)
        a_dev = torch.zeros(T, K, requires_grad=True)
        w_par = torch.zeros(n_parent, requires_grad=True)
        w_dev = torch.zeros(T, requires_grad=True)
        params = [a_par, a_dev, w_par, w_dev]
    opt = torch.optim.Adam(params, lr=lr)

    def build():
        if parent is None:
            return a_logit, logw, (lam * (a_logit ** 2).mean() + lam_w * (logw ** 2).mean())
        al = a_par[pa] + a_dev
        lw = w_par[pa] + w_dev
        return al, lw, lam * (a_dev ** 2).mean() + lam * (w_dev ** 2).mean() + lam_w * (w_par ** 2).mean()

    def gate(idx):
        al, lw, _ = build()
        pi = torch.softmax(logm[idx] + lw[None], dim=1)
        return pi @ torch.softmax(al, dim=1)

    for it in range(steps):
        opt.zero_grad()
        p = gate(trn)
        loss = -(r[trn] * torch.log(p + 1e-9)).sum(1).mean()
        al, lw, reg = build()
        (loss + reg).backward()
        opt.step()
    with torch.no_grad():
        al, lw, _ = build()
        pall = torch.softmax(logm + lw[None], dim=1) @ torch.softmax(al, dim=1)
        return pall.numpy().astype(np.float64), torch.softmax(al, 1).numpy(), lw.numpy()


fits = {}
for level, m, kw in (("class", m_cls, {}), ("subclass", m_sub, {"parent": parent, "n_parent": m_cls.shape[1]})):
    best = None
    for lam in ((0.01, 0.1, 1.0) if level == "class" else (0.1, 1.0, 10.0)):
        gate, A, logw = fit_deconv(m, lam=lam, **kw)
        v = gate_nll(gate[va], loglik[va]).mean()
        print(f"  {level} lam={lam}: val {v:.4f}", flush=True)
        if best is None or v < best[0]:
            best = (v, lam, gate, A, logw)
    score(f"MERFISH {level} deconv (lam={best[1]})", best[2])
    fits[level] = best
    np.savez(DATA / f"deconv_{level}.npz", gate=best[2].astype(np.float32), A=best[3], logw=best[4], lam=best[1])

(DATA / "deconv_scores.json").write_text(json.dumps(results, indent=2))
