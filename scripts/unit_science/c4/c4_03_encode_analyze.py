"""Project the C4 ground-truth units into the IBL unit-model latent space and analyse it.

1. 3D ACG: log-time resampling of the spikeinterface linear 3D ACG with ephysatlas.iblnpyx
   (identical to ephysatlas.cells.compute_3d_acgs).
2. Encode waveform / ACG / stPC with the released autoencoder (Hugging Face Hub); latents are
   standardized with the release's latent scaler. Without a population, the stPC input is set to
   zero and the stPC latent dimensions are dropped (LATENT_SET="wave+acg"), which also matches the
   inputs C4 uses (waveform + 3D ACG).
3. UMAP (2D, 3D) coloured by ground truth; clustering with K = number of classes; classification
   with leave-one-session-out cross-validation and class-balanced weights; assignment to the 25
   brain-wide putative types of the model.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _common import encoder  # noqa: E402
from ephysatlas.iblnpyx import convert_acg_log  # noqa: E402

OUT = Path.home() / "ephys-atlas" / "results" / "unit_science" / "c4"
LATENT_SET = sys.argv[1] if len(sys.argv) > 1 else "wave+acg"  # "wave+acg", "wave+acg+stpc", "wave", "acg"
CLASSES = ["PkC_ss", "PkC_cs", "MLI", "MFB", "GoC"]

units = pd.read_csv(OUT / "c4_units.csv")
wz = np.load(OUT / "c4_waveforms.npz", allow_pickle=True)
assert (wz["uid"] == units.uid.to_numpy()).all()
al = np.load(OUT / "c4_acg3d_linear.npz", allow_pickle=True)
pos = {u: i for i, u in enumerate(al["uid"])}
lin = al["acg3d_linear"][[pos[u] for u in units.uid]]
acg = np.stack([convert_acg_log(a, cbin=1.0, cwin=2000.0, n_log_bins=100)[0] for a in lin]).astype(np.float32)
stpc_path = OUT / "c4_stpc.npz"
if stpc_path.exists():
    sz = np.load(stpc_path, allow_pickle=True)
    sp = {u: i for i, u in enumerate(sz["uid"])}
    stpc = np.stack([sz["stpc"][sp[u]] if u in sp else np.full(sz["stpc"].shape[1], np.nan) for u in units.uid]).astype(np.float32)
else:
    stpc = np.full((len(units), 161), np.nan, np.float32)
has_stpc = np.isfinite(stpc).all(1)
MIN_NEIGHBOURS = 20
popf = OUT / "c4_stpc_population.csv"
if popf.exists():
    pop = pd.read_csv(popf).set_index("uid").reindex(units.uid)
    has_stpc &= (pop.population.to_numpy() == "full session") & (pop.n_neighbours_500um.to_numpy() >= MIN_NEIGHBOURS)
np.savez(OUT / "c4_model_inputs.npz", uid=units.uid.to_numpy(), waveform=wz["waveforms"], acg=acg, stpc=stpc)

enc = encoder()
z = enc.encode(wz["waveforms"], acg, np.nan_to_num(stpc), standardize=True)
mods = enc.cfg.active_modalities()
d = z.shape[1] // len(mods)
blocks = {m: slice(i * d, (i + 1) * d) for i, m in enumerate(mods)}
print("modalities", mods, "latent", z.shape, "units with stPC", int(has_stpc.sum()))
keep = {"wave+acg": ["waveform", "acg"], "wave+acg+stpc": ["waveform", "acg", "stpc"], "wave": ["waveform"], "acg": ["acg"]}[LATENT_SET]
cols = np.concatenate([np.arange(blocks[m].start, blocks[m].stop) for m in keep])
sel = units.label.isin(CLASSES).to_numpy() & (has_stpc if "stpc" in keep else True)
Z, y, sess = z[sel][:, cols], units.label.to_numpy()[sel], units.session.to_numpy()[sel]
print(LATENT_SET, "units", len(y), pd.Series(y).value_counts().to_dict())

# brain-wide putative types: the global GMM marginalised over the stPC dimensions (all units)
from scipy.stats import multivariate_normal  # noqa: E402

g = enc._gmm
wa = np.concatenate([np.arange(blocks[m].start, blocks[m].stop) for m in ("waveform", "acg")])
logp = np.stack([np.log(g.weights_[k]) + multivariate_normal(g.means_[k, wa], g.covariances_[k][np.ix_(wa, wa)], allow_singular=True).logpdf(z[:, wa])
                 for k in range(g.n_components)], 1)
comp_all = logp.argmax(1)
comp = comp_all[sel]

# --- UMAP --------------------------------------------------------------------------------------
# UMAP runs in c4_04 (an environment with umap-learn); placeholders here
emb2 = np.full((len(Z), 2), np.nan)
emb3 = np.full((len(Z), 3), np.nan)

# --- clustering, K = number of classes ---------------------------------------------------------
from scipy.optimize import linear_sum_assignment  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import adjusted_rand_score, balanced_accuracy_score, confusion_matrix, f1_score, normalized_mutual_info_score  # noqa: E402
from sklearn.mixture import GaussianMixture  # noqa: E402

present = [c for c in CLASSES if (y == c).any()]
K = len(present)
Zp = PCA(n_components=min(10, Z.shape[1]), random_state=0).fit_transform(Z)
best = None
for seed in range(50):
    g = GaussianMixture(K, covariance_type="full", reg_covar=1e-3, n_init=1, random_state=seed).fit(Zp)
    if best is None or g.lower_bound_ > best.lower_bound_:
        best = g
cl = best.predict(Zp)
C = confusion_matrix(y, cl, labels=present) if False else pd.crosstab(pd.Categorical(y, present), cl).reindex(columns=range(K), fill_value=0).to_numpy()
# match clusters to classes maximizing balanced (per-class recall) agreement, so small classes count
rec = C / C.sum(1, keepdims=True)
r, c = linear_sum_assignment(-rec)
mapping = {int(cc): present[rr] for rr, cc in zip(r, c)}
y_cl = np.array([mapping.get(int(k), "unmatched") for k in cl])
clust = {"K": K, "ARI": adjusted_rand_score(y, cl), "NMI": normalized_mutual_info_score(y, cl),
         "balanced_accuracy_matched": balanced_accuracy_score(y, y_cl), "accuracy_matched": float(np.mean(y == y_cl))}

# --- supervised: leave-one-session-out, class-balanced --------------------------------------
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import LeaveOneGroupOut, LeaveOneOut  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402


def cv_predict(make, splitter, groups=None):
    pred = np.empty(len(y), dtype=object)
    for tr, te in splitter.split(Z, y, groups):
        m = make().fit(Z[tr], y[tr]); pred[te] = m.predict(Z[te])
    return pred


models = {"logreg": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000)),
          "kNN5": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5, weights="distance"))}
sup = {}
for name, mk in models.items():
    for cvname, spl, grp in (("leave-one-session-out", LeaveOneGroupOut(), sess), ("leave-one-unit-out", LeaveOneOut(), None)):
        p = cv_predict(mk, spl, grp)
        sup[f"{name}/{cvname}"] = {"accuracy": float(np.mean(p == y)), "balanced_accuracy": balanced_accuracy_score(y, p),
                                   "macro_F1": f1_score(y, p, average="macro"),
                                   "per_class_recall": {c: float(np.mean(p[y == c] == c)) for c in present},
                                   "confusion": confusion_matrix(y, p, labels=present).tolist()}
        if name == "logreg" and cvname == "leave-one-session-out":
            pred_main = p
        if name == "logreg" and cvname == "leave-one-unit-out":
            pred_loo = p
labs = units.lab.to_numpy()[sel]
cross = {}
for tr_lab, te_lab in (("hull", "hausser"), ("hausser", "hull")):
    trm, tem = labs == tr_lab, labs == te_lab
    if trm.sum() and tem.sum():
        m = models["logreg"]().fit(Z[trm], y[trm]); p = m.predict(Z[tem])
        cross[f"train {tr_lab} -> test {te_lab}"] = {"n_test": int(tem.sum()), "accuracy": float(np.mean(p == y[tem])),
                                                    "balanced_accuracy": balanced_accuracy_score(y[tem], p), "macro_F1": f1_score(y[tem], p, average="macro"),
                                                    "confusion": confusion_matrix(y[tem], p, labels=present).tolist()}
res_cross = cross
# like-for-like with C4: latents + one-hot Phyllum layer (C4 uses the layer as an input)
lay = units.layer.fillna("unknown").to_numpy()[sel]
L = (lay[:, None] == np.array(sorted(set(lay)))[None]).astype(float)
Zl = np.c_[Z, 3 * L]
for cvname, spl, grp in (("leave-one-unit-out", LeaveOneOut(), None), ("leave-one-session-out", LeaveOneGroupOut(), sess)):
    pred = np.empty(len(y), dtype=object)
    for tr, te in spl.split(Zl, y, grp):
        pred[te] = models["logreg"]().fit(Zl[tr], y[tr]).predict(Zl[te])
    sup[f"logreg+layer/{cvname}"] = {"accuracy": float(np.mean(pred == y)), "balanced_accuracy": balanced_accuracy_score(y, pred),
                                     "macro_F1": f1_score(y, pred, average="macro"), "per_class_recall": {c: float(np.mean(pred[y == c] == c)) for c in present},
                                     "confusion": confusion_matrix(y, pred, labels=present).tolist()}
    if cvname == "leave-one-unit-out":
        pred_loo_layer = pred
res = {"cross_lab": res_cross, "latent_set": LATENT_SET, "n_units": int(len(y)), "classes": present, "counts": {c: int((y == c).sum()) for c in present},
       "clustering_gmm": clust, "cluster_confusion": C.tolist(), "cluster_mapping": mapping, "supervised": sup}
(OUT / f"c4_results_{LATENT_SET}.json").write_text(json.dumps(res, indent=1, default=float))
np.savez(OUT / f"c4_embeddings_{LATENT_SET}.npz", uid=units.uid.to_numpy()[sel], label=y, session=sess, latent=Z, umap2=emb2, umap3=emb3,
         cluster=cl, cluster_label=y_cl, pred=pred_main, pred_loo=pred_loo, pred_loo_layer=pred_loo_layer, lab=labs, z_all=z[sel], component=comp)
print(json.dumps({k: v for k, v in res.items() if k not in ("supervised", "cluster_confusion", "cross_lab")}, indent=1, default=float))
for k, v in res_cross.items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "confusion"})
for k, v in sup.items():
    print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "confusion"})
