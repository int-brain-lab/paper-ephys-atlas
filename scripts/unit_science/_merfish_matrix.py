"""MERFISH class x putative cell type bubble matrix (Figure A, panel a), shared by the figure scripts.

P(putative type | class) comes from the units' posterior class assignments of the neuronal
class-level deconvolution (s13/s14), shrunk toward the brain-wide type frequencies. Columns are grouped
by the main brain region of each type, in the division order of the MERFISH rows, then ordered by the
class each type is most over-represented in (boxed).
"""
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from _common import DATA, type_label

DIV = {"Cortex/HPF": ("01", "02", "03", "04", "05", "06", "07"), "CNU": ("08", "09", "10", "11", "13"),
       "HY": ("12", "14", "15", "16", "17"), "TH": ("18",), "MB": ("19", "20", "21", "22"),
       "HB": ("23", "24", "25", "26", "27"), "CB": ("28", "29")}
DCOL = {"Cortex/HPF": "#67BB75", "CNU": "#88C3E7", "HY": "#C65A4F", "TH": "#E37A89", "MB": "#C579BE", "HB": "#F6A88D", "CB": "#D7B528"}  # Cosmos colors of _release.COSMOS_COLORS
REG2DIV = {"Isocortex": "Cortex/HPF", "HPF": "Cortex/HPF", "OLF": "Cortex/HPF", "CTXsp": "Cortex/HPF", "CNU": "CNU", "HY": "HY",
           "TH": "TH", "MB": "MB", "HB": "HB", "CB": "CB"}


def matrix(shrink_units=1000):
    """Return names, P(type | class) [T, K], enrichment, units per class, purity table."""
    names = np.load(DATA / "deconv_class_neuronal.npz", allow_pickle=True)["names"].astype(str)
    resp = np.load(DATA / "resp.npy").astype(np.float64)
    q = np.load(DATA / "q_class_neuronal.npy").astype(np.float64)
    n_tk = q.T @ resp; n_t = n_tk.sum(1); p_k = resp.mean(0)
    A = (n_tk + shrink_units * p_k) / (n_t[:, None] + shrink_units)
    pur = pd.read_csv(DATA / "putative_type_purity.csv").set_index("k")
    return names, A, np.log2(A / p_k[None]), n_t, pur


def column_order(A, pur, column_order="region"):
    K = A.shape[1]
    best = A.argmax(0)
    type_div = [REG2DIV.get(pur.loc[k, "region"], "HB") for k in range(K)]
    rank = np.array([list(DIV).index(d) for d in type_div])
    keys = (-A[best, np.arange(K)], best, rank) if column_order == "region" else (-A[best, np.arange(K)], best)
    order = np.lexsort(keys)
    return order, best, [type_div[k] for k in order]


def draw(ax, fig, highlight=None, shrink_units=1000, order_by="region", size=260, label_fs=5.5):
    """Draw the bubble matrix on ax; highlight = {component: color} for tick labels. Returns column order."""
    names, A, ENR, n_t, pur = matrix(shrink_units)
    T, K = A.shape
    order, best, col_div = column_order(A, pur, order_by)
    yy, xx = np.meshgrid(range(T), range(K), indexing="ij")
    Pv, Ev = A[:, order], ENR[:, order]
    sel = Ev > 0
    im = ax.scatter(xx[sel], yy[sel], s=size * Pv[sel], c=Ev[sel], cmap="Reds", vmin=0, vmax=3, lw=0, zorder=2)
    ax.set_xlim(-0.6, K - 0.45); ax.set_ylim(T - 0.5, -0.5)
    ax.set_yticks(range(T)); ax.set_yticklabels(names, fontsize=label_fs)
    for t, nt in enumerate(n_t):
        ax.text(K + 0.1, t, f"{nt:,.0f}", fontsize=4.5, va="center", ha="left", color="0.4")
    ax.text(K + 0.1, -1.0, "units", fontsize=4.5, ha="left", color="0.4")
    row_div = [next(d for d, ids in DIV.items() if n[:2] in ids) for n in names]
    for t, d in enumerate(row_div):
        ax.add_patch(Rectangle((K - 0.45, t - 0.5), 0.4, 1, color=DCOL[d], clip_on=False, lw=0))
    for j, k in enumerate(order):
        ax.add_patch(Rectangle((j - 0.5, -1.7), 1, 0.9, color=DCOL[col_div[j]], clip_on=False, lw=0))
        ax.add_patch(Rectangle((j - 0.5, best[k] - 0.5), 1, 1, fill=False, ec="0.2", lw=0.4, zorder=3))
    ax.grid(color="0.93", lw=0.3, zorder=0); ax.set_axisbelow(True)
    if order_by == "region":
        for j in range(1, K):
            if col_div[j] != col_div[j - 1]:
                ax.axvline(j - 0.5, color="0.45", lw=0.6, zorder=1)
        for d in dict.fromkeys(col_div):
            js = [j for j, c in enumerate(col_div) if c == d]
            ax.text(np.mean(js), -1.85, d, ha="center", va="bottom", fontsize=5, clip_on=False)
    short = {"Isocortex": "CTX"}
    xl = ["\n".join((type_label(k), short.get(pur.loc[k, "region"], pur.loc[k, "region"]), f"{pur.loc[k, 'width_ms']:.2f}")) for k in order]
    ax.set_xticks(range(K)); ax.set_xticklabels(xl, fontsize=4.8)
    for k, col in (highlight or {}).items():
        lbl = ax.get_xticklabels()[int(np.flatnonzero(order == k)[0])]
        lbl.set_color(col); lbl.set_fontweight("bold")
    ax.set_xlabel("electrophysiological phenotype / main region / median spike width (ms)", fontsize=6)
    ax.set_ylabel("MERFISH class", labelpad=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.06); cb.set_label("enrichment, log2 P(phenotype | class) / P(phenotype)", fontsize=5.5)
    for v in (0.05, 0.2, 0.4):
        ax.scatter([], [], s=size * v, color="0.5", lw=0, label=f"{v:g}")
    leg = ax.legend(title="P(phenotype | class)", fontsize=5, title_fontsize=5, frameon=False, loc="upper left", bbox_to_anchor=(1.13, 0.0),
                    labelspacing=1.0, ncol=3, columnspacing=0.6)
    ax.add_artist(leg)
    ax.legend([Rectangle((0, 0), 1, 1, color=c) for c in DCOL.values()], DCOL.keys(), loc="lower center", ncol=7, frameon=False, fontsize=5.5,
              bbox_to_anchor=(0.5, 1.075))
    return order
