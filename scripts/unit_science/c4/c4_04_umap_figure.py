"""UMAP (2D/3D) of the C4 ground-truth units in the IBL unit-model latent space, clustering and
classification panels. Runs in an environment with umap-learn (here the behavioral-ephys-atlas venv).
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import umap  # noqa: E402

# This environment need not have the paper's packages: ephys_atlas.paths from the repository's sources.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sources"))
from ephys_atlas.paths import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "unit_science" / "c4"
LATENT_SET = sys.argv[1] if len(sys.argv) > 1 else "wave+acg"
C4_REPORTED = json.loads((OUT / "c4_reported.json").read_text()) if (OUT / "c4_reported.json").exists() else None
COLORS = {"PkC_ss": "#1f77b4", "PkC_cs": "#17becf", "MLI": "#d62728", "MFB": "#2ca02c", "GoC": "#9467bd"}
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "font.family": "Arial"})

e = np.load(OUT / f"c4_embeddings_{LATENT_SET}.npz", allow_pickle=True)
res = json.loads((OUT / f"c4_results_{LATENT_SET}.json").read_text())
Z, y, cl = e["latent"], e["label"].astype(str), e["cluster"]
classes = res["classes"]
emb2 = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(Z)
emb3 = umap.UMAP(n_components=3, n_neighbors=15, min_dist=0.3, random_state=0).fit_transform(Z)
np.savez(OUT / f"c4_umap_{LATENT_SET}.npz", uid=e["uid"], umap2=emb2, umap3=emb3)

fig = plt.figure(figsize=(7.2, 7.6))
gs = fig.add_gridspec(3, 3, hspace=0.6, wspace=0.35, height_ratios=[1, 1, 0.55])
counts = {c: int((y == c).sum()) for c in classes}
# (a) 2D, ground truth
ax = fig.add_subplot(gs[0, 0])
for c in classes:
    m = y == c
    ax.scatter(emb2[m, 0], emb2[m, 1], s=10, color=COLORS[c], label=f"{c} ({counts[c]})", lw=0.2, ec="w")
ax.set_title("ground truth", fontsize=7); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
ax.legend(frameon=False, fontsize=5.5, loc="best")
ax.text(-0.12, 1.05, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
# (b) 3D, ground truth
ax = fig.add_subplot(gs[0, 1], projection="3d")
for c in classes:
    m = y == c
    ax.scatter(emb3[m, 0], emb3[m, 1], emb3[m, 2], s=6, color=COLORS[c], depthshade=False)
ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([]); ax.set_title("ground truth, 3D UMAP", fontsize=7)
ax.view_init(elev=20, azim=45)
# (c) 2D, clusters (GMM, K = number of classes), labelled by their matched class
ax = fig.add_subplot(gs[0, 2])
mapping = {int(k): v for k, v in res["cluster_mapping"].items()}
CL_COLORS = ["#e6ab02", "#7570b3", "#1b9e77", "#e7298a", "#66a61e", "#a6761d", "#666666"]
for i, k in enumerate(np.unique(cl)):
    m = cl == k
    vals, cnt = np.unique(y[m], return_counts=True)
    maj = f"{vals[cnt.argmax()]} {cnt.max()}/{m.sum()}"
    ax.scatter(emb2[m, 0], emb2[m, 1], s=10, color=CL_COLORS[i % len(CL_COLORS)], marker="o", lw=0.2, ec="k", label=f"cluster {k}: {maj}")
ax.set_title(f"GMM clusters, K = {res['clustering_gmm']['K']} (ARI {res['clustering_gmm']['ARI']:.2f})", fontsize=7)
ax.set_xticks([]); ax.set_yticks([]); ax.legend(frameon=False, fontsize=5, loc="best")
ax.text(-0.12, 1.05, "b", transform=ax.transAxes, fontweight="bold", fontsize=9)


def conf(ax, M, title, xlabels):
    M = np.asarray(M, float)
    R = M / np.maximum(M.sum(1, keepdims=True), 1)
    ax.imshow(R, cmap="Blues", vmin=0, vmax=1)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, f"{100 * R[i, j]:.0f}%\n({int(M[i, j])})", ha="center", va="center", fontsize=4.8, color="w" if R[i, j] > 0.6 else "k")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes); ax.set_xticks(range(len(xlabels))); ax.set_xticklabels(xlabels, rotation=45, ha="right")
    ax.set_ylabel("ground truth"); ax.set_title(title, fontsize=7)


# (d) clustering confusion (clusters ordered by matched class)
ax = fig.add_subplot(gs[1, 0])
C = np.asarray(res["cluster_confusion"])
maj = {k: classes[int(C[:, k].argmax())] for k in range(C.shape[1])}
order = sorted(range(C.shape[1]), key=lambda k: (classes.index(maj[k]), -C[:, k].max()))
conf(ax, C[:, order], "clusters vs ground truth", [f"cluster {k}\n(mostly {maj[k]})" for k in order])
ax.text(-0.35, 1.05, "c", transform=ax.transAxes, fontweight="bold", fontsize=9)
# (e) supervised confusion (logistic regression, leave-one-session-out)
s = res["supervised"]["logreg/leave-one-session-out"]
ax = fig.add_subplot(gs[1, 1])
conf(ax, s["confusion"], "classifier (leave-one-session-out)", classes)
ax.set_xlabel("predicted")
ax.text(-0.35, 1.05, "d", transform=ax.transAxes, fontweight="bold", fontsize=9)
# (f) metrics
ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
lines = [f"units: {res['n_units']} ({', '.join(f'{c} {n}' for c, n in counts.items())})",
         f"latents: {LATENT_SET} (pretrained IBL unit model, not refit)", "",
         "unsupervised GMM (K = number of classes):",
         f"  ARI {res['clustering_gmm']['ARI']:.2f}, NMI {res['clustering_gmm']['NMI']:.2f}",
         f"  matched accuracy {100 * res['clustering_gmm']['accuracy_matched']:.0f}%, balanced {100 * res['clustering_gmm']['balanced_accuracy_matched']:.0f}%", "",
         "logistic regression, class-balanced:"]
for cv in ("leave-one-session-out", "leave-one-unit-out"):
    r = res["supervised"][f"logreg/{cv}"]
    lines.append(f"  {cv}: acc {100 * r['accuracy']:.0f}%, balanced {100 * r['balanced_accuracy']:.0f}%, macro F1 {r['macro_F1']:.2f}")
if C4_REPORTED:
    lines += ["", "C4 (Beau et al. 2025), reported:"] + [f"  {k}: {v}" for k, v in C4_REPORTED.items()]
ax.text(0, 1, "\n".join(lines), va="top", fontsize=5.5, family="monospace")
ax.text(-0.05, 1.05, "e", transform=ax.transAxes, fontweight="bold", fontsize=9)
# (f) assignment to the 25 brain-wide putative types (GMM marginalised over the stPC dimensions)
if "component" in e.files and (e["component"] >= 0).all():
    comp = e["component"]
    used = np.unique(comp)
    M = np.array([[np.sum((y == c) & (comp == k)) for k in used] for c in classes])
    ax = fig.add_subplot(gs[2, :])
    R = M / M.sum(1, keepdims=True)
    ax.imshow(R, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if M[i, j]:
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=5.5, color="w" if R[i, j] > 0.5 else "k")
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes)
    ax.set_xticks(range(len(used))); ax.set_xticklabels([f"c{k}" for k in used])
    ax.set_xlabel("brain-wide putative type of the unit model (most likely component; GMM marginalised over stPC)")
    ax.text(-0.06, 1.08, "f", transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(OUT / f"c4_latent_analysis_{LATENT_SET}.png", dpi=250, bbox_inches="tight")
fig.savefig(OUT / f"c4_latent_analysis_{LATENT_SET}.pdf", bbox_inches="tight")
print("saved")
