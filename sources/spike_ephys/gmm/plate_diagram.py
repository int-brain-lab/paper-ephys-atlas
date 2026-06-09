"""
Plate diagram for the brain region-dependent mixture model.

Model:
    pi_r  ~ Dir(alpha)             region-specific mixing weights
    theta_k ~ G(lambda)            shared component parameters
    z_n   ~ Cat(pi_{r(n)})         latent component assignment for neuron n
    x_n   ~ p( . | theta_{z_n})    observed waveform features

Install:
    pip install daft-pgm

Run:
    python plate_diagram.py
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


def _load_real(path: Path = REAL_DATA_NPZ):
    """Load (region_weights (R,K), templates (K,T), pop (K,)) or None."""
    if not path.exists():
        return None
    d = np.load(path)
    return d["region_weights"], d["templates"], d["component_pop"]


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
    node_kw = {"fontsize": 17}
    plate_kw = {"fontsize": 15}
    pgm = daft.PGM(observed_style="shaded")

    # Hyperparameters (small filled dots; label nudged upward)
    pgm.add_node("alpha",  r"$\alpha$",  1.0, 2.9, fixed=True, offset=(0, 8),
                 **node_kw)
    pgm.add_node("lambda", r"$\lambda$", 4.0, 2.9, fixed=True, offset=(0, 8),
                 **node_kw)

    # Latent random variables (open circles)
    pgm.add_node("pi",    r"$\pi_r$",    1.0, 1.9, **node_kw)
    pgm.add_node("theta", r"$\theta_k$", 4.0, 1.9, **node_kw)
    pgm.add_node("z",     r"$z_n$",      1.0, 1.0, **node_kw)

    # Observed variable (shaded circle)
    pgm.add_node("x", r"$x_n$", 2.5, 1.0, observed=True, **node_kw)

    # Conditional dependencies
    pgm.add_edge("alpha",  "pi")
    pgm.add_edge("lambda", "theta")
    pgm.add_edge("pi",     "z")
    pgm.add_edge("z",      "x")
    pgm.add_edge("theta",  "x")

    # Plates ([x, y, width, height] in grid units)
    # Outer R plate: regions. Contains pi_r and the inner N_r plate.
    # Extra bottom padding leaves room for the R label below the N_r plate.
    pgm.add_plate([0.4, 0.1, 2.7, 2.1], label=r"$R$",
                  shift=-0.1, position="bottom left", **plate_kw)

    # Inner N_r plate: neurons within region r.
    pgm.add_plate([0.5, 0.5, 2.5, 1.0], label=r"$N_r$",
                  shift=-0.1, position="bottom right", **plate_kw)

    # K plate: components, shared across regions (sits OUTSIDE R).
    # Top edge aligned with R plate's top edge (y=2.2).
    pgm.add_plate([3.5, 1.2, 1.0, 1.0], label=r"$K$",
                  shift=-0.1, position="bottom right", **plate_kw)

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


def _mock_region_weights(R: int, K: int, rng) -> np.ndarray:
    """(R, K) Dirichlet-sampled rows that sum to 1."""
    return rng.dirichlet(np.ones(K) * 0.7, R)


def _mock_waveform(k_idx: int, t: np.ndarray, rng) -> np.ndarray:
    """Visually distinct mock spike templates, one per component index.

    Shapes (k=0..4) cycle through: narrow fast-spike, wide pyramidal-like,
    triphasic, positive monophasic (axonal), double-trough/burst. Higher
    indices fall back to a width/amplitude-randomised biphasic.
    """
    g = lambda c, w: np.exp(-((t - c) / w) ** 2)
    shape = k_idx % 5
    if shape == 0:                                   # narrow fast-spike
        return -1.0 * g(0.00, 0.05) + 0.55 * g(0.10, 0.06)
    if shape == 1:                                   # wide pyramidal-like
        return -0.85 * g(0.00, 0.16) + 0.50 * g(0.32, 0.30)
    if shape == 2:                                   # triphasic
        return (+0.45 * g(-0.18, 0.07)
                - 0.95 * g(+0.02, 0.08)
                + 0.55 * g(+0.22, 0.11))
    if shape == 3:                                   # positive monophasic / axonal
        return 0.95 * g(0.05, 0.11) - 0.12
    # shape == 4: double-trough / bursty
    return (-0.70 * g(-0.05, 0.06)
            - 0.55 * g(+0.20, 0.07)
            + 0.30 * g(+0.45, 0.10))


# Curated subset of visually distinct components from the dropaxonal fit
# (narrow biphasic, wide biphasic, wide triphasic, narrow triphasic, low rebound).
ILLUSTRATIVE_COMPONENTS = (5, 0, 14, 15, 4)


ILLUSTRATIVE_REGIONS = (0, 4, 6, 9, 10)


def make_full_figure(R: int | None = None, K: int | None = None,
                     seed: int = 0, use_real: bool = True,
                     component_indices: tuple | None = ILLUSTRATIVE_COMPONENTS,
                     region_indices: tuple | None = ILLUSTRATIVE_REGIONS):
    """3-panel figure: per-region stacked-bar mixing weights (left), plate
    diagram (middle, enlarged), and K component templates as rounded cards
    (right). Bars are renormalized to sum to 1 across the displayed subset.
    """
    real = _load_real() if use_real else None
    if real is not None:
        region_weights, templates, _pop = real        # (R,K0), (K0,T), (K0,)
        if component_indices is not None:
            idx = np.asarray(component_indices)
            region_weights = region_weights[:, idx]
            templates = templates[idx]
            region_weights = region_weights / region_weights.sum(
                axis=1, keepdims=True).clip(min=1e-12)
        if region_indices is not None:
            region_weights = region_weights[np.asarray(region_indices)]
        R, K = region_weights.shape
        t = np.arange(templates.shape[1])
    else:
        R = R or 5
        K = K or 4
        rng = np.random.default_rng(seed)
        region_weights = _mock_region_weights(R, K, rng)
        t = np.linspace(-0.5, 0.8, 240)
        templates = np.stack([_mock_waveform(k, t, rng) for k in range(K)])

    # Muted, distinctive palette in the spirit of the reference illustration.
    palette = [
        "#6B5BBF",  # indigo
        "#3F8E6B",  # teal-green
        "#A87B2C",  # ochre
        "#B5503D",  # brick
        "#894C8E",  # plum
        "#5B6FA9",  # slate-blue
        "#356D55",  # deep teal
        "#9A6622",  # bronze
        "#8C402A",  # russet
        "#3F5384",  # navy
    ]
    colors = [palette[i % len(palette)] for i in range(K)]

    bg = "white"
    card_bg = "#F5F2ED"
    text_color = "#222222"

    fig_h = 7.5
    fig = plt.figure(figsize=(15, fig_h), facecolor=bg)

    # Figure-coord regions for the three panels.
    bar_x0,   bar_w   = 0.06, 0.20
    plate_x0, plate_w = 0.28, 0.50
    cards_x0, cards_w = 0.80, 0.17
    # Plate spans full height; side panels are vertically squeezed and centered.
    top_y, bot_y = 0.94, 0.06
    side_top, side_bot = 0.82, 0.18

    # ----- Left: per-region stacked horizontal bars (truncated) -----
    # Show region 1, region 2, ⋮ (omitted), region R; within each bar show
    # component 1, component 2, ⋯ (aggregated middle), component K.
    ax_b = fig.add_axes([bar_x0, side_bot, bar_w, side_top - side_bot])
    ax_b.set_facecolor(bg)

    disp_region_idx = [0, 1, 2, R - 1]
    disp_region_labels = ["Region 1", "Region 2", "Region 3", r"Region $R$"]

    n_disp = len(disp_region_idx)
    disp_weights = np.zeros((n_disp, 4))   # cols: c1, c2, middle, cK
    for i, r in enumerate(disp_region_idx):
        disp_weights[i, 0] = region_weights[r, 0]
        disp_weights[i, 1] = region_weights[r, 1]
        disp_weights[i, 2] = (region_weights[r, 2:K - 1].sum()
                              if K > 3 else 0.0)
        disp_weights[i, 3] = region_weights[r, K - 1]

    mid_grey = "#DCDCDC"
    seg_colors = [colors[0], colors[1], mid_grey, colors[K - 1]]

    y_bars = np.array([0.0, 1.0, 2.0, 4.0])
    y_ellipsis = 3.0

    cum = np.zeros(n_disp)
    for si in range(4):
        ax_b.barh(y_bars, disp_weights[:, si], left=cum,
                  color=seg_colors[si], height=0.68, edgecolor="none")
        cum += disp_weights[:, si]

    # Horizontal ellipsis text in each bar's middle segment.
    for i in range(n_disp):
        mid_w = disp_weights[i, 2]
        if mid_w > 0.03:
            cx = disp_weights[i, 0] + disp_weights[i, 1] + mid_w / 2
            ax_b.text(cx, y_bars[i], "⋯",
                      ha="center", va="center",
                      fontsize=14, color=text_color)

    # Vertical ellipsis row for omitted middle regions.
    ax_b.text(0.5, y_ellipsis, "⋮",
              ha="center", va="center", fontsize=24, color=text_color)

    ax_b.set_yticks([0, 1, 2, 4])
    ax_b.set_yticklabels(disp_region_labels,
                         fontsize=14, color=text_color)
    ax_b.set_ylim(4.6, -0.6)
    ax_b.set_xlim(0, 1)
    ax_b.set_xticks([])
    for s in ax_b.spines.values():
        s.set_visible(False)
    ax_b.tick_params(left=False)
    ax_b.set_title(r"mixing weights $\pi_r$",
                   fontsize=16, color=text_color, pad=10)

    # ----- Middle: plate diagram (raster of daft figure) -----
    pgm = make_plate_diagram()
    plate_img = _plate_image_from_daft(pgm)
    ax_pgm = fig.add_axes([plate_x0, bot_y, plate_w, top_y - bot_y])
    ax_pgm.imshow(plate_img)
    ax_pgm.axis("off")

    # ----- Right: components 1, 2, ..., K (truncated) as cards -----
    fig.text(cards_x0 + cards_w / 2, side_top + 0.015,
             "component templates",
             fontsize=16, ha="center", va="bottom", color=text_color)

    # Slot layout: card_1, card_2, ellipsis (half-height), card_K.
    gap = 0.012
    ellipsis_frac = 0.5
    n_card_slots = 3
    total_units = n_card_slots + ellipsis_frac
    n_gaps = 3
    unit_h = (side_top - side_bot - n_gaps * gap) / total_units

    slots = [
        ("card", 0,     unit_h),                  # component 1
        ("card", 1,     unit_h),                  # component 2
        ("ellipsis", None, unit_h * ellipsis_frac),
        ("card", K - 1, unit_h),                  # component K
    ]
    labels = {0: "component 1", 1: "component 2", K - 1: r"component $K$"}

    cursor_y = side_top
    for kind, k_idx, slot_h in slots:
        cursor_y -= slot_h
        if kind == "ellipsis":
            fig.text(cards_x0 + cards_w / 2, cursor_y + slot_h / 2,
                     "⋮",   # vertical ellipsis
                     fontsize=24, ha="center", va="center",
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
                 fontsize=13, ha="center", va="center", color=text_color)
        cursor_y -= gap

    # ----- Expansion guide lines (plate → side panels) -----
    # Approximate figure-coord positions of pi_r and theta_k nodes inside the
    # plate image. These are eyeballed; tune if the plate axes is resized.
    pi_anchor = (0.353, 0.575)
    theta_anchor = (0.715, 0.575)
    bar_right_x = bar_x0 + bar_w
    cards_left_x = cards_x0
    guide_kw = dict(color="#999999", lw=0.7,
                    transform=fig.transFigure, zorder=-5)

    for y_target in (side_top, side_bot):
        fig.add_artist(mlines.Line2D(
            [pi_anchor[0], bar_right_x],
            [pi_anchor[1], y_target], **guide_kw))
        fig.add_artist(mlines.Line2D(
            [theta_anchor[0], cards_left_x],
            [theta_anchor[1], y_target], **guide_kw))

    return fig


if __name__ == "__main__":
    # Plain plate diagram
    make_plate_diagram()
    plt.savefig("plate_diagram.pdf", bbox_inches="tight")
    plt.savefig("plate_diagram.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Plate diagram + side illustrations
    fig = make_full_figure(R=5, K=4)
    fig.savefig("plate_diagram_full.pdf", bbox_inches="tight")
    fig.savefig("plate_diagram_full.png", dpi=300, bbox_inches="tight")
    plt.show()
