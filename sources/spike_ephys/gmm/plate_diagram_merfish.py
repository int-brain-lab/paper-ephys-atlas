"""
Plate diagram for the MERFISH-prior GMM model.

Model:
    W       ~ p(. | alpha)            T x K conversion matrix, p(z|t) = W[:, t]
    theta_k ~ G(lambda)               GMM component params (mu_k, Sigma_k)
    m_n     (observed)                MERFISH cell-type distribution at
                                      neuron n's CCF location (atlas lookup)
    t_n     ~ Cat(m_n)                latent MERFISH cell type
    z_n     ~ Cat(W[:, t_n])          latent GMM component
    x_n     ~ N(theta_{z_n})          observed waveform features

Implementation: spike_ephys/gmm/merfish_prior.py (GMMEncoder).

Install:
    pip install daft-pgm

Run:
    python plate_diagram_merfish.py
"""

import io
from pathlib import Path

import numpy as np

import daft
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.lines as mlines
from matplotlib.patches import Rectangle, FancyBboxPatch


REAL_DATA_NPZ = Path(
    "/projects/bdeu/hyu12/data/ephys-atlas/gmm_merfish_results_dropaxonal/"
    "component_templates.npz"
)

ILLUSTRATIVE_COMPONENTS = (5, 0, 14, 15, 4)


def _round_plate_corners(ax, rounding_size: float = 0.15) -> None:
    """Replace daft's plate Rectangles with FancyBboxPatch (rounded corners)."""
    new = []
    for patch in list(ax.patches):
        if type(patch) is Rectangle:
            x, y = patch.get_xy()
            w, h = patch.get_width(), patch.get_height()
            new.append(FancyBboxPatch(
                (x, y), w, h,
                boxstyle=f"round,pad=0,rounding_size={rounding_size}",
                ec=patch.get_edgecolor(),
                fc="none",
                lw=patch.get_linewidth(),
                zorder=0,
            ))
            patch.remove()
    for p in new:
        ax.add_patch(p)


def make_plate_diagram():
    pgm = daft.PGM(observed_style="shaded")

    # Hyperparameters (small filled dots; label nudged upward)
    pgm.add_node("alpha",  r"$\alpha$",  2.5, 3.5, fixed=True, offset=(0, 8))
    pgm.add_node("lambda", r"$\lambda$", 4.5, 3.5, fixed=True, offset=(0, 8))

    # Global parameter W (conversion matrix) and per-component theta_k
    pgm.add_node("W",     r"$W$",       2.5, 2.6)
    pgm.add_node("theta", r"$\theta_k$", 4.5, 2.6)

    # Per-neuron variables — m_n, t_n stacked vertically below z_n.
    pgm.add_node("z", r"$z_n$", 2.5, 1.7)
    pgm.add_node("x", r"$x_n$", 3.5, 1.7, observed=True)
    pgm.add_node("t", r"$t_n$", 2.5, 0.9)
    pgm.add_node("m", r"$m_n$", 2.5, 0.1, observed=True)

    # Conditional dependencies
    pgm.add_edge("alpha",  "W")
    pgm.add_edge("lambda", "theta")
    pgm.add_edge("m",      "t")
    pgm.add_edge("t",      "z")
    pgm.add_edge("W",      "z")
    pgm.add_edge("z",      "x")
    pgm.add_edge("theta",  "x")

    # Plates ([x, y, width, height] in grid units)
    # N plate: neurons. Contains m_n, t_n, z_n, x_n.
    pgm.add_plate([1.9, -0.4, 2.0, 2.6], label=r"$N$",
                  shift=-0.1, position="bottom left")

    # K plate: GMM components, sits OUTSIDE N.
    pgm.add_plate([4.1, 1.9, 0.8, 1.0], label=r"$K$",
                  shift=-0.1, position="bottom right")

    ax = pgm.render()
    _round_plate_corners(ax, rounding_size=0.15)
    return pgm


def _plate_image_from_daft(pgm, dpi: int = 250) -> np.ndarray:
    """Render the daft figure into an in-memory PNG and return as an array."""
    buf = io.BytesIO()
    pgm.figure.savefig(buf, format="png", dpi=dpi,
                       bbox_inches="tight", transparent=True)
    plt.close(pgm.figure)
    buf.seek(0)
    return mpimg.imread(buf)


def _load_real(path: Path = REAL_DATA_NPZ):
    """Load (W (T,K), templates (K,T_samples), pop (K,)) or None.
    W is per-celltype-row so rows sum to 1 across components.
    """
    if not path.exists():
        return None
    d = np.load(path)
    if "W_kt" not in d.files:
        return None
    W_kt = d["W_kt"]                     # (K, T)
    return W_kt.T, d["templates"], d["component_pop"]


def make_full_figure(seed: int = 0, use_real: bool = True,
                     component_indices: tuple | None = ILLUSTRATIVE_COMPONENTS,
                     type_indices: tuple | None = (0, 1, 2, -1)):
    """3-panel composite for the MERFISH GMM:
        - left: stacked horizontal bars per cell-type t showing W[:, t]
        - middle: merfish plate diagram (enlarged)
        - right: K component templates as rounded cards
    type_indices selects which cell types to display (default: types 1, 2, 3
    and the last one, with a vertical ellipsis between).
    """
    real = _load_real() if use_real else None
    if real is None:
        raise RuntimeError(
            f"Real data file not found: {REAL_DATA_NPZ}. "
            "Run the precompute script first."
        )
    type_weights, templates, _pop = real          # (T, K0), (K0, T_samples)
    if component_indices is not None:
        idx = np.asarray(component_indices)
        type_weights = type_weights[:, idx]
        templates = templates[idx]
        type_weights = type_weights / type_weights.sum(
            axis=1, keepdims=True).clip(min=1e-12)
    T_full, K = type_weights.shape
    t = np.arange(templates.shape[1])

    palette = [
        "#6B5BBF", "#3F8E6B", "#A87B2C", "#B5503D", "#894C8E",
        "#5B6FA9", "#356D55", "#9A6622", "#8C402A", "#3F5384",
    ]
    colors = [palette[i % len(palette)] for i in range(K)]

    bg = "white"
    card_bg = "#F5F2ED"
    text_color = "#222222"

    fig_h = 7.5
    fig = plt.figure(figsize=(15, fig_h), facecolor=bg)

    bar_x0,   bar_w   = 0.06, 0.20
    plate_x0, plate_w = 0.28, 0.50
    cards_x0, cards_w = 0.80, 0.17
    top_y, bot_y = 0.94, 0.06
    side_top, side_bot = 0.82, 0.18

    # ----- Left: per-cell-type stacked bars (truncated) -----
    ax_b = fig.add_axes([bar_x0, side_bot, bar_w, side_top - side_bot])
    ax_b.set_facecolor(bg)

    # Resolve type_indices: allow -1 to mean "last".
    disp_t_idx = [(T_full + i if i < 0 else i) for i in type_indices]
    disp_t_labels = [f"Type {i + 1}" if i != T_full - 1 else r"Type $T$"
                     for i in disp_t_idx]

    n_disp = len(disp_t_idx)
    disp_weights = np.zeros((n_disp, 4))            # cols: c1, c2, middle, cK
    for i, ti in enumerate(disp_t_idx):
        disp_weights[i, 0] = type_weights[ti, 0]
        disp_weights[i, 1] = type_weights[ti, 1]
        disp_weights[i, 2] = (type_weights[ti, 2:K - 1].sum()
                              if K > 3 else 0.0)
        disp_weights[i, 3] = type_weights[ti, K - 1]

    mid_grey = "#DCDCDC"
    seg_colors = [colors[0], colors[1], mid_grey, colors[K - 1]]

    # Place displayed types at y=[0, 1, 2, 4]; ellipsis row at y=3.
    y_bars = np.array([0.0, 1.0, 2.0, 4.0])
    y_ellipsis = 3.0

    cum = np.zeros(n_disp)
    for si in range(4):
        ax_b.barh(y_bars, disp_weights[:, si], left=cum,
                  color=seg_colors[si], height=0.68, edgecolor="none")
        cum += disp_weights[:, si]

    for i in range(n_disp):
        mid_w = disp_weights[i, 2]
        if mid_w > 0.03:
            cx = disp_weights[i, 0] + disp_weights[i, 1] + mid_w / 2
            ax_b.text(cx, y_bars[i], "⋯",
                      ha="center", va="center",
                      fontsize=12, color=text_color)

    ax_b.text(0.5, y_ellipsis, "⋮",
              ha="center", va="center", fontsize=22, color=text_color)

    ax_b.set_yticks([0, 1, 2, 4])
    ax_b.set_yticklabels(disp_t_labels, fontsize=11, color=text_color)
    ax_b.set_ylim(4.6, -0.6)
    ax_b.set_xlim(0, 1)
    ax_b.set_xticks([])
    for s in ax_b.spines.values():
        s.set_visible(False)
    ax_b.tick_params(left=False)
    ax_b.set_title(r"conversion matrix $W[:,\,t]$",
                   fontsize=13, color=text_color, pad=10)

    # ----- Middle: merfish plate diagram (raster) -----
    pgm = make_plate_diagram()
    plate_img = _plate_image_from_daft(pgm)
    ax_pgm = fig.add_axes([plate_x0, bot_y, plate_w, top_y - bot_y])
    ax_pgm.imshow(plate_img)
    ax_pgm.axis("off")

    # ----- Right: components 1, 2, ..., K (truncated) as cards -----
    fig.text(cards_x0 + cards_w / 2, side_top + 0.015,
             "component templates",
             fontsize=13, ha="center", va="bottom", color=text_color)

    gap = 0.012
    ellipsis_frac = 0.5
    n_card_slots = 3
    total_units = n_card_slots + ellipsis_frac
    n_gaps = 3
    unit_h = (side_top - side_bot - n_gaps * gap) / total_units

    slots = [
        ("card", 0,     unit_h),
        ("card", 1,     unit_h),
        ("ellipsis", None, unit_h * ellipsis_frac),
        ("card", K - 1, unit_h),
    ]
    labels = {0: "component 1", 1: "component 2", K - 1: r"component $K$"}

    cursor_y = side_top
    for kind, k_idx, slot_h in slots:
        cursor_y -= slot_h
        if kind == "ellipsis":
            fig.text(cards_x0 + cards_w / 2, cursor_y + slot_h / 2,
                     "⋮", fontsize=22, ha="center", va="center",
                     color=text_color)
            cursor_y -= gap
            continue

        card = FancyBboxPatch(
            (cards_x0, cursor_y), cards_w, slot_h,
            boxstyle="round,pad=0,rounding_size=0.018",
            ec=colors[k_idx], fc=card_bg,
            lw=1.5, transform=fig.transFigure, zorder=-10,
        )
        fig.patches.append(card)

        wave_pad_x = 0.010
        wave_x0 = cards_x0 + wave_pad_x
        wave_w = cards_w - 2 * wave_pad_x
        wave_y0 = cursor_y + slot_h * 0.32
        wave_h = slot_h * 0.62
        ax_k = fig.add_axes([wave_x0, wave_y0, wave_w, wave_h])
        ax_k.plot(t, templates[k_idx], color=colors[k_idx], lw=2.8)
        for s in ax_k.spines.values():
            s.set_visible(False)
        ax_k.set_xticks([]); ax_k.set_yticks([])
        ax_k.set_facecolor("none")
        max_abs = float(np.max(np.abs(templates[k_idx])))
        ax_k.set_ylim(-1.15 * max_abs, 1.15 * max_abs)

        fig.text(cards_x0 + cards_w / 2, cursor_y + slot_h * 0.14,
                 labels[k_idx],
                 fontsize=11, ha="center", va="center", color=text_color)
        cursor_y -= gap

    # ----- Expansion guide lines -----
    # Anchor points are eyeballed for the merfish plate layout (W and theta_k
    # are both at upper-mid height inside the plate axes).
    w_anchor = (0.435, 0.700)         # left edge of W node
    theta_anchor = (0.685, 0.700)     # right edge of theta_k node
    bar_right_x = bar_x0 + bar_w
    cards_left_x = cards_x0
    guide_kw = dict(color="#999999", lw=0.7,
                    transform=fig.transFigure, zorder=-5)
    for y_target in (side_top, side_bot):
        fig.add_artist(mlines.Line2D(
            [w_anchor[0], bar_right_x],
            [w_anchor[1], y_target], **guide_kw))
        fig.add_artist(mlines.Line2D(
            [theta_anchor[0], cards_left_x],
            [theta_anchor[1], y_target], **guide_kw))

    return fig


if __name__ == "__main__":
    # Plain plate diagram
    make_plate_diagram()
    plt.savefig("plate_diagram_merfish.pdf", bbox_inches="tight")
    plt.savefig("plate_diagram_merfish.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Composite with side panels
    fig = make_full_figure()
    fig.savefig("plate_diagram_merfish_full.pdf", bbox_inches="tight")
    fig.savefig("plate_diagram_merfish_full.png", dpi=300, bbox_inches="tight")
    plt.show()
