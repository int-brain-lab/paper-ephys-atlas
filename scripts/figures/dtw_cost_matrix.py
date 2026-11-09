"""The DTW cost-matrix schematic: how the alignment compares recorded channels with the prediction.

a. The RMS LF the channel-level model predicts along an insertion's histology trace, and the
   recorded one.
b. The squared distance of the recorded channels to one window of the prediction.
c. The recorded channels shifted along the prediction.
d. The cost matrix those shifts build.

No longer in the paper; export_arxiv_figures.py still copies it.
"""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.patches import Rectangle

from iblatlas.atlas import AllenAtlas
from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig

from ephysatlas.alignment.data import load_probe
from ephysatlas.alignment.models import ChannelModel
from ephysatlas.spatial_encoder.utils import FEATURE_LIST

from _release import (
    CHANNEL_MODEL_REPO_ID,
    CHANNEL_MODEL_TAG,
    VINTAGE,
    check_features,
    figures_dir as FIGURES_DIR,
    reconstructed_track,
)
from _panel_labels import panel_label, place_panel_labels
from auto_alignment import safe_limits

TARGET_PID = "2c7b7191-cb21-4f4e-ac8f-3345803337f7"
SAVE_PATH = FIGURES_DIR / "dtw_cost_matrix.pdf"


def _sample_cartoon_vectors(pred_vec, rec_vec, step=20):
    pred_vec = np.asarray(pred_vec, float)
    rec_vec = np.asarray(rec_vec, float)

    n_pred = 12
    n_rec = 7

    pred_idx = np.linspace(
        0,
        min(len(pred_vec) - 1, step * (n_pred - 1)),
        n_pred,
    ).astype(int)
    rec_idx = np.linspace(
        0,
        min(len(rec_vec) - 1, step * (n_rec - 1)),
        n_rec,
    ).astype(int)

    return pred_vec[pred_idx], rec_vec[rec_idx]


def _draw_panel_a(ax, *, pred_vec, rec_vec):
    """Two vertical feature vectors shown side by side."""
    pred_s, rec_s = _sample_cartoon_vectors(pred_vec, rec_vec)
    vmin, vmax = safe_limits(np.r_[pred_s, rec_s])
    norm = plt.Normalize(vmin, vmax)
    cmap = plt.get_cmap("viridis")

    ax.axis("off")

    n_max = max(len(pred_s), len(rec_s))
    cell_h = 0.72 / n_max
    y_top = 0.82
    box_w = 0.18

    ax.text(
        0.29,
        0.96,
        "Predicted feature\nvalues (N)",
        ha="center",
        va="top",
    )
    ax.text(
        0.71,
        0.96,
        "Recorded feature\nvalues (M)",
        ha="center",
        va="top",
    )

    for i, value in enumerate(pred_s):
        y = y_top - (i + 1) * cell_h
        ax.add_patch(
            Rectangle(
                (0.29 - box_w / 2, y),
                box_w,
                cell_h * 0.9,
                facecolor=cmap(norm(value)),
                edgecolor="black",
                lw=0.4,
            )
        )

    for i, value in enumerate(rec_s):
        y = y_top - (i + 1) * cell_h
        ax.add_patch(
            Rectangle(
                (0.71 - box_w / 2, y),
                box_w,
                cell_h * 0.9,
                facecolor=cmap(norm(value)),
                edgecolor="black",
                lw=0.4,
            )
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def _draw_panel_b(ax, *, pred_vec, rec_vec):
    """Elementwise L2 computation for one candidate alignment."""
    pred_s, rec_s = _sample_cartoon_vectors(pred_vec, rec_vec)
    n = min(len(rec_s), len(pred_s))
    pred_s = pred_s[:n]
    rec_s = rec_s[:n]

    vmin, vmax = safe_limits(np.r_[pred_s, rec_s])
    norm = plt.Normalize(vmin, vmax)
    cmap = plt.get_cmap("viridis")

    dist = (pred_s - rec_s) ** 2
    dmin, dmax = safe_limits(dist)
    dnorm = plt.Normalize(dmin, dmax)
    dcmap = plt.get_cmap("inferno")

    ax.axis("off")
    ax.plot(
        [0.02, 0.02],
        [0.02, 0.98],
        transform=ax.transAxes,
        color="0.45",
        lw=0.9,
        ls="--",
    )

    ax.text(0.22, 0.96, "pred", ha="center", va="top")
    ax.text(0.48, 0.96, "true", ha="center", va="top")
    ax.text(0.80, 0.96, "$L_2$\ndistance", ha="center", va="top")

    cell_h = 0.78 / max(1, n)
    y_top = 0.86

    for i in range(n):
        y = y_top - (i + 1) * cell_h

        ax.add_patch(
            Rectangle(
                (0.17, y),
                0.10,
                cell_h * 0.78,
                facecolor=cmap(norm(pred_s[i])),
                edgecolor="black",
                lw=0.35,
            )
        )
        ax.text(0.35, y + cell_h * 0.39, "−", ha="center", va="center")
        ax.add_patch(
            Rectangle(
                (0.43, y),
                0.10,
                cell_h * 0.78,
                facecolor=cmap(norm(rec_s[i])),
                edgecolor="black",
                lw=0.35,
            )
        )

        ax.annotate(
            "",
            xy=(0.69, y + cell_h * 0.39),
            xytext=(0.57, y + cell_h * 0.39),
            xycoords="axes fraction",
            arrowprops=dict(
                arrowstyle="->",
                lw=0.65,
                color="black",
            ),
        )

        ax.add_patch(
            Rectangle(
                (0.73, y),
                0.15,
                cell_h * 0.78,
                facecolor=dcmap(dnorm(dist[i])),
                edgecolor="black",
                lw=0.35,
            )
        )

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def _draw_panel_c(ax, *, pred_vec, rec_vec, step=20):
    """
    Predicted trace and vertically shifted recorded windows.

    The shifted recorded vectors are narrower and spaced farther apart so
    their colored outlines do not overlap.
    """
    pred_s, rec_s = _sample_cartoon_vectors(pred_vec, rec_vec, step=step)
    n_pred = len(pred_s)
    n_rec = len(rec_s)
    n_shifts = min(4, max(1, n_pred - n_rec + 1))

    vmin, vmax = safe_limits(np.r_[pred_s, rec_s])
    norm = plt.Normalize(vmin, vmax)
    cmap = plt.get_cmap("viridis")
    shift_colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple"]

    ax.axis("off")
    ax.text(0.20, 0.96, "Predicted trace", ha="center", va="top")
    ax.text(
        0.67,
        0.96,
        "Recorded trace shifted\nalong predicted trace",
        ha="center",
        va="top",
    )

    y_top = 0.88
    cell_h = 0.72 / max(1, n_pred)

    # Keep the predicted trace clearly visible.
    pred_w = 0.16

    # Smaller recorded vectors with wider spacing.
    rec_w = 0.085
    x_centers = np.linspace(0.47, 0.88, n_shifts)

    for i, value in enumerate(pred_s):
        y = y_top - (i + 1) * cell_h
        ax.add_patch(
            Rectangle(
                (0.20 - pred_w / 2, y),
                pred_w,
                cell_h * 0.88,
                facecolor=cmap(norm(value)),
                edgecolor="black",
                lw=0.35,
            )
        )

    for shift, (x_center, color) in enumerate(
        zip(x_centers, shift_colors[:n_shifts])
    ):
        for i, value in enumerate(rec_s):
            y_idx = i + shift
            y = y_top - (y_idx + 1) * cell_h

            ax.add_patch(
                Rectangle(
                    (x_center - rec_w / 2, y),
                    rec_w,
                    cell_h * 0.78,
                    facecolor=cmap(norm(value)),
                    edgecolor=color,
                    lw=0.9,
                )
            )

        ax.text(
            x_center,
            0.105,
            f"shift {shift}",
            rotation=90,
            ha="center",
            va="center",
            color=color,
            fontsize=5.2,
        )

    ax.text(0.68, 0.035, "…", fontsize=13, ha="center", va="center")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)


def _draw_panel_d(ax, *, pred_vec, rec_vec, step=20):
    """
    Cost-matrix construction with columns corresponding to shifts.

    Each constructed column is outlined using the same color assigned to
    that shift in panel c.
    """
    pred_s, rec_s = _sample_cartoon_vectors(pred_vec, rec_vec, step=step)

    n_pred = len(pred_s)
    n_rec = len(rec_s)
    n_cols = max(1, n_pred - n_rec + 1)

    matrix = np.full((n_rec, n_cols), np.nan)
    for shift in range(n_cols):
        matrix[:, shift] = (
            pred_s[shift : shift + n_rec] - rec_s
        ) ** 2

    vals = matrix[np.isfinite(matrix)]
    vmin, vmax = safe_limits(vals)

    im = ax.imshow(
        matrix,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
    )

    shift_colors = [
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:purple",
    ]

    # Add a colored outline around the first constructed columns.
    # Rectangle coordinates are in image data units, where each pixel spans
    # [column-0.5, column+0.5] and [row-0.5, row+0.5].
    n_colored = min(len(shift_colors), n_cols)
    for col in range(n_colored):
        ax.add_patch(
            Rectangle(
                (col - 0.5, -0.5),
                1.0,
                n_rec,
                fill=False,
                edgecolor=shift_colors[col],
                linewidth=1.5,
                zorder=5,
            )
        )

    ax.set_title("Cost matrix construction", pad=2)
    ax.set_xlabel("Shift [# channels]")
    ax.set_ylabel("Recorded feature index")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return im


def plot_dtw_cost_matrix(pred_rms_lf, rec_rms_lf, save_path, dpi=600):
    """The panels from the RMS LF predicted along the histology trace and the recorded one."""
    figure_style()

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0], 6.5)

    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.0, 1.2],
        hspace=0.20,
    )

    # Top row: a = vectors, b = one-shift L2 computation.
    gs_top = GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer[0],
        width_ratios=[0.82, 1.18],
        wspace=0.08,
    )
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_b = fig.add_subplot(gs_top[0, 1])

    _draw_panel_a(
        ax_a,
        pred_vec=pred_rms_lf,
        rec_vec=rec_rms_lf,
    )
    _draw_panel_b(
        ax_b,
        pred_vec=pred_rms_lf,
        rec_vec=rec_rms_lf,
    )
    panel_label(ax_a, "a")
    panel_label(ax_b, "b")

    # Bottom row: c = shifted windows, d = cost matrix.
    gs_bottom = GridSpecFromSubplotSpec(
        1,
        2,
        subplot_spec=outer[1],
        width_ratios=[1.18, 0.92],
        wspace=0.10,
    )
    ax_c = fig.add_subplot(gs_bottom[0, 0])
    ax_d = fig.add_subplot(gs_bottom[0, 1])

    _draw_panel_c(
        ax_c,
        pred_vec=pred_rms_lf,
        rec_vec=rec_rms_lf,
    )
    im = _draw_panel_d(
        ax_d,
        pred_vec=pred_rms_lf,
        rec_vec=rec_rms_lf,
    )

    panel_label(ax_c, "c")
    panel_label(ax_d, "d")

    cbar = fig.colorbar(
        im,
        ax=ax_d,
        fraction=0.035,
        pad=0.02,
    )
    cbar.set_label(r"$L_2$ distance", labelpad=2)
    cbar.ax.tick_params(length=2, pad=1)

    fig.subplots_adjust(left=0.04, right=0.975, top=0.975, bottom=0.06)
    place_panel_labels(fig, columns=["bd"])

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
        pad_inches=0.02,
    )
    plt.close(fig)


def main():
    model = ChannelModel(CHANNEL_MODEL_REPO_ID, CHANNEL_MODEL_TAG)
    # The recorded features are in FEATURE_LIST order, the model's in its release's.
    check_features(model.features, FEATURE_LIST)
    rms_lf = list(FEATURE_LIST).index("rms_lf")
    # The released model's prediction along the insertion's histology trace (what the alignment
    # compares the recorded channels with).
    trace = reconstructed_track(TARGET_PID, AllenAtlas())
    predicted = model.unstandardize(model.encoder.predict_xyz(trace, standardized=True))
    recorded = load_probe(TARGET_PID, VINTAGE)["features"]
    plot_dtw_cost_matrix(predicted[:, rms_lf], recorded[:, rms_lf], SAVE_PATH)
    print("all done")


if __name__ == "__main__":
    main()

