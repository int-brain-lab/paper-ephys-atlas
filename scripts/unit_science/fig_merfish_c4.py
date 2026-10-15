"""Figure A (v4): MERFISH classes vs putative cell types, and comparison with C4 (Beau et al. 2025)
on the 207 opto-tagged / CS-SS ground-truth cerebellar units of the C4 database (Hull + Hausser).

Needs scripts/unit_science/c4: c4_01 (extract), c4_02 (ACG, spikeinterface env), c4_03 (encode and
analyse, wave+acg), c4_04 (UMAP, umap-learn env).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import _merfish_matrix as mm
from _common import OUTF, type_label

C4 = Path.home() / "ephys-atlas" / "results" / "unit_science" / "c4"
CLASSES = ["PkC_ss", "PkC_cs", "MLI", "MFB", "GoC"]
NAMES = {"PkC_ss": "PC simple spike", "PkC_cs": "PC complex spike", "MLI": "MLI", "MFB": "mossy fibre", "GoC": "Golgi"}
COLORS = {"PkC_ss": "#1f77b4", "PkC_cs": "#17becf", "MLI": "#d62728", "MFB": "#2ca02c", "GoC": "#9467bd"}
# C4, Beau et al. 2025 Fig 5E (leave-one-unit-out, with layer, no confidence threshold), row percentages
C4_CONF = {"PkC_ss": [97.1, 0, 2.9, 0, 0], "PkC_cs": [0, 100, 0, 0, 0], "MLI": [0, 0, 92.6, 7.4, 0],
           "MFB": [0, 0, 6.7, 90.0, 3.3], "GoC": [5.6, 0, 0, 0, 94.4]}
C4_N = {"PkC_ss": 69, "PkC_cs": 58, "MLI": 27, "MFB": 30, "GoC": 18}
C4_OVERALL = {"accuracy": 0.960, "balanced_accuracy": 0.948, "macro_F1": 0.946}


def c4_scores():
    """Accuracy, balanced accuracy and macro F1 implied by the published C4 confusion matrix (Fig 5E)."""
    counts = np.array([[C4_CONF[c][j] / 100 * C4_N[c] for j in range(5)] for c in CLASSES])
    recall = np.diag(counts) / counts.sum(1)
    precision = np.diag(counts) / counts.sum(0)
    f1 = 2 * precision * recall / (precision + recall)
    return {"accuracy": np.trace(counts) / counts.sum(), "balanced_accuracy": recall.mean(), "macro_F1": f1.mean()}


C4_OVERALL = c4_scores()
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "font.family": "Arial"})

e = np.load(C4 / "c4_embeddings_wave+acg.npz", allow_pickle=True)
res = json.loads((C4 / "c4_results_wave+acg.json").read_text())
um = np.load(C4 / "c4_umap_wave+acg.npz", allow_pickle=True)
assert (um["uid"] == e["uid"]).all()
y, lab, comp = e["label"].astype(str), e["lab"].astype(str), e["component"]

fig = plt.figure(figsize=(7.2, 9.8))
outer = fig.add_gridspec(3, 1, height_ratios=[1.45, 0.9, 0.9], hspace=0.6)

# (a) MERFISH classes x putative types; highlight the types the ground-truth classes fall into
major = {}
for c in CLASSES:
    v, n = np.unique(comp[y == c], return_counts=True)
    for k in v[n >= 0.25 * n.sum()]:
        major.setdefault(int(k), COLORS[c])
ax = fig.add_subplot(outer[0])
order = mm.draw(ax, fig, highlight=major)
ax.text(-0.2, 1.01, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)

SHORTN = {"PkC_ss": "PC ss", "PkC_cs": "PC cs", "MLI": "MLI", "MFB": "MF", "GoC": "GoC"}
row1 = outer[1].subgridspec(1, 2, wspace=0.3, width_ratios=[1, 1.5])
row2 = outer[2].subgridspec(1, 3, wspace=0.6, width_ratios=[1, 1, 1.5])

# (b) UMAP of the ground-truth units in the unit-model latent space
ax = fig.add_subplot(row1[0])
for c in CLASSES:
    for l, mk in (("hull", "o"), ("hausser", "^")):
        m = (y == c) & (lab == l)
        ax.scatter(um["umap2"][m, 0], um["umap2"][m, 1], s=9, marker=mk, color=COLORS[c], lw=0.2, ec="w",
                   label=f"{NAMES[c]} ({(y == c).sum()})" if l == "hull" else None)
ax.scatter([], [], marker="o", color="0.5", s=9, label="Hull lab"); ax.scatter([], [], marker="^", color="0.5", s=9, label="Hausser lab")
ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel("UMAP 1"); ax.set_ylabel("UMAP 2")
ax.set_title(f"{len(y)} ground-truth units in the unit-model latent space", fontsize=6.5)
ax.legend(frameon=False, fontsize=4.8, loc="best", handletextpad=0.1, labelspacing=0.3)
ax.text(-0.1, 1.05, "b", transform=ax.transAxes, fontweight="bold", fontsize=9)

# (c) ground-truth class -> brain-wide putative type (types defined without labels)
ax = fig.add_subplot(row1[1])
tot = {k: int((comp == k).sum()) for k in order}
used = [k for k in order if tot[k] >= 3]
cols = used + ["other"]
M = np.array([[np.sum((y == c) & (comp == k)) for k in used] + [np.sum((y == c) & ~np.isin(comp, used))] for c in CLASSES])
R = M / M.sum(1, keepdims=True)
ax.imshow(R, cmap="Greys", vmin=0, vmax=1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if M[i, j]:
            ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=5, color="w" if R[i, j] > 0.5 else "k")
ax.set_yticks(range(len(CLASSES))); ax.set_yticklabels([SHORTN[c] for c in CLASSES])
ax.set_xticks(range(len(cols))); ax.set_xticklabels([type_label(k) if k != "other" else "other" for k in cols], fontsize=5.5)
for t, k in zip(ax.get_xticklabels(), cols):
    if k in major:
        t.set_color(major[k]); t.set_fontweight("bold")
ax.set_xlabel("brain-wide putative type of the unit model (no labels used)")
ax.set_title("ground-truth class vs putative type (units)", fontsize=6.5)
ax.text(-0.1, 1.05, "c", transform=ax.transAxes, fontweight="bold", fontsize=9)


def conf(ax, Rpct, title, n):
    Rpct = np.asarray(Rpct, float)
    ax.imshow(Rpct, cmap="Blues", vmin=0, vmax=100)
    for i in range(Rpct.shape[0]):
        for j in range(Rpct.shape[1]):
            if Rpct[i, j] > 0:
                ax.text(j, i, f"{Rpct[i, j]:.0f}", ha="center", va="center", fontsize=5, color="w" if Rpct[i, j] > 60 else "k")
    ax.set_yticks(range(5)); ax.set_yticklabels([f"{SHORTN[c]} ({n[c]})" for c in CLASSES], fontsize=5.5)
    ax.set_xticks(range(5)); ax.set_xticklabels([SHORTN[c] for c in CLASSES], rotation=45, ha="right", fontsize=5.5)
    ax.set_xlabel("predicted"); ax.set_title(title, fontsize=6.5)


# (d) ours: linear classifier on the frozen latents + layer, leave-one-unit-out (as C4)
s_layer = res["supervised"]["logreg+layer/leave-one-unit-out"]
C = np.asarray(s_layer["confusion"], float)
ax = fig.add_subplot(row2[0])
conf(ax, 100 * C / C.sum(1, keepdims=True), f"unit model + layer\nmacro F1 = {s_layer['macro_F1']:.2f}",
     {c: int((y == c).sum()) for c in CLASSES})
ax.set_ylabel("ground truth")
ax.text(-0.55, 1.08, "d", transform=ax.transAxes, fontweight="bold", fontsize=9)

# (e) C4, as published
ax = fig.add_subplot(row2[1])
conf(ax, [C4_CONF[c] for c in CLASSES], f"C4 + layer (published)\nmacro F1 = {C4_OVERALL['macro_F1']:.2f}", C4_N)
ax.text(-0.55, 1.08, "e", transform=ax.transAxes, fontweight="bold", fontsize=9)

# (f) per-class recall and overall scores
ax = fig.add_subplot(row2[2])
sup = res["supervised"]
conds = [("unit model, no layer", sup["logreg/leave-one-unit-out"], "#9ecae1"),
         ("unit model + layer", s_layer, "#3182bd"),
         ("C4 + layer (published)", {"per_class_recall": {c: C4_CONF[c][i] / 100 for i, c in enumerate(CLASSES)}, **C4_OVERALL}, "0.25")]
groups = [SHORTN[c] for c in CLASSES] + ["bal.\nacc.", "macro\nF1"]
w = 0.26
for j, (nm, r, col) in enumerate(conds):
    vals = [r["per_class_recall"][c] for c in CLASSES] + [r["balanced_accuracy"], r["macro_F1"]]
    ax.bar(np.arange(len(groups)) + (j - 1) * w, vals, width=w, color=col, label=nm)
ax.axvline(4.5, color="0.7", lw=0.5)
ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, fontsize=5.5); ax.set_ylim(0.3, 1.02); ax.set_ylabel("recall / score")
ax.legend(frameon=False, fontsize=4.8, loc="upper left", bbox_to_anchor=(0, -0.18), ncol=2)
ax.set_title("leave-one-unit-out, as in C4", fontsize=6.5)
ax.text(-0.15, 1.08, "f", transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.savefig(OUTF / "putative_merfish_c4.png", dpi=250, bbox_inches="tight")
fig.savefig(OUTF / "putative_merfish_c4.pdf", bbox_inches="tight")
print("saved", {k: round(v, 3) for k, v in s_layer.items() if isinstance(v, float)})
