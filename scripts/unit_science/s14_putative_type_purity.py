"""Purity of each putative cell type (GMM component) for one MERFISH class and one brain region.

Uses the neuronal class-level deconvolution (s13): posterior class of every unit
q_it ~ pi_t(x_i) sum_k r_ik A_tk, then P(t | k) = sum_i r_ik q_it / sum_i r_ik. Region purity is the
share of the component's units (hard labels) in its most frequent Cosmos region.
"""
import numpy as np
import pandas as pd
from iblatlas.regions import BrainRegions

from _common import DATA, arrays, units

br = BrainRegions(); acr = dict(zip(br.id, br.acronym))
df = units(); df["cosmos"] = df.cosmos_id.map(acr); df["beryl"] = df.beryl_id.map(acr)
resp = arrays()["resp"].astype(np.float64)
fit = np.load(DATA / "deconv_class_neuronal.npz", allow_pickle=True)
A, logw, names, mask = fit["A"].astype(np.float64), fit["logw"].astype(np.float64), fit["names"], fit["neuronal_mask"]
m = np.load(DATA / "m_class.npy").astype(np.float64)[:, mask]
logpi = np.log(m + 1e-6) + logw[None]
pi = np.exp(logpi - logpi.max(1, keepdims=True)); pi /= pi.sum(1, keepdims=True)
q = pi * (resp @ A.T); q /= q.sum(1, keepdims=True)
np.save(DATA / "q_class_neuronal.npy", q.astype(np.float32))
Ptk = (q.T @ resp) / resp.sum(0)[None]
acg = np.load(DATA / "unit_acg_stpc.npz")
df["burst_index"] = acg["burst_index"]; df["stpc_peak"] = acg["stpc_peak"]
lab = df.gmm_label.to_numpy()
rows = []
for k in range(resp.shape[1]):
    s = df[lab == k]
    reg = s.cosmos.value_counts(normalize=True); ber = s.beryl.value_counts(normalize=True)
    t = int(np.argmax(Ptk[:, k]))
    rows.append({"k": k, "n": len(s), "class": names[t], "class_purity": Ptk[t, k], "argmax_A": names[int(np.argmax(A[:, k]))],
                 "region": reg.index[0], "region_purity": reg.iloc[0], "top_beryl": ", ".join(f"{a} {b:.0%}" for a, b in ber.head(3).items()),
                 "width_ms": s.ms_spike_width_secs.median() * 1e3, "narrow": (s.ms_spike_width_secs * 1e3 < 0.35).mean(),
                 "fr_Hz": s.firing_rate.median(), "burst_idx": s.burst_index.median(), "coupling": s.coupling_strength.median()})
res = pd.DataFrame(rows).sort_values("class_purity", ascending=False)
res.to_csv(DATA / "putative_type_purity.csv", index=False)
pd.set_option("display.width", 300)
print(res.round(3).to_string(index=False))
