from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
import textwrap
from typing import NamedTuple

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.colors import TwoSlopeNorm
import numpy as np

from ibl_style.style import figure_style
from ibl_style.utils import double_column_fig
from iblatlas.atlas import AllenAtlas
from iblatlas.plots import plot_points_on_slice

from ephysatlas.unit_level_encoder.baselines import RegionalGaussianBaseline, SpatialKDEBaseline

# The model comes from the Hugging Face Hub and data/outputs live outside the repository, through
# the shared figure helpers (sibling modules of this script).
from _release import UNIT_MODEL_REPO_ID, VINTAGE, data_dir, figures_dir, unit_release
from unit_level_vis import (
    feature_nll_comparison,
    probe_clustered_mean_se,
    publication_feature_slice_data,
    reconstruction_examples_all_modalities,
    get_model_space_waveform_features,
    voxel_conditional_feature_nll,
    voxel_ids,
)



@dataclass
class FigureConfig:
    repo_id: str = UNIT_MODEL_REPO_ID
    vintage: str = VINTAGE
    prepared_data_dir: Path = data_dir / "unit_level_model_data" / "prepared_data"
    save_path: Path = figures_dir / "supp_figure2_unit_model_validation.pdf"
    dpi: int = 600
    seed: int = 0
    reconstruction_examples_per_modality: int = 2
    # Spatial resolution of the figure. Panel b predicts the model maps on a grid of this step and
    # pools the observed TEST units in cubes of this size centred on the grid points; panel c scores
    # every TEST unit against each method's predictions pooled over its cube. Only cubes holding at
    # least min_units_per_voxel TEST units are shown (b) and scored (c).
    voxel_um: float = 200.0
    min_units_per_voxel: int = 5
    # Panel c: draws of each method's predictive distribution per TEST unit.
    nll_samples_per_test_unit: int = 16
    # Panel-b colour scale: per row, these quantiles of the observed TEST voxel means, centred on
    # their median -- the spatial signal, not the unit-to-unit spread. The observed column shows
    # the voxels on the slice as dots of panel_b_dot_diameter_pt (larger than a voxel at print
    # size, so their colour stays visible; smaller than the former 5 pt boxes, so they overlap less).
    panel_b_color_quantiles: tuple[float, float] = (0.02, 0.98)
    panel_b_cmap: str = "berlin"
    panel_b_dot_diameter_pt: float = 3.0
    # Panel a: per modality, candidates are drawn from this many random TEST units and kept when
    # their reconstruction error of that modality is in this best quantile.
    panel_a_candidate_pool: int = 2048
    panel_a_quality_quantile: float = 0.2
    # TEMPORARY diagnostics. Set False later to disable all extra outputs.
    run_diagnostics: bool = True
    diagnostics_dir: Path = figures_dir / "supp_fig2_diagnostics"
    region_diagnostic_max_units: int = 120
    region_diagnostic_samples_per_unit: int = 2


METHOD_ORDER = (
    "Cosmos Gaussian",
    "Beryl Gaussian",
    "KDE",
    "Conditional GMM",
    "Conditional + local exemplars",
)

PANEL_B_COLUMN_ORDER = ("Observed TEST",) + METHOD_ORDER

# Reference scored in the diagnostics only: random TRAIN units, ignoring position.
LOCATION_AGNOSTIC = "Location-agnostic (TRAIN units)"


class PanelFeature(NamedTuple):
    """A waveform feature shown in panels b and c."""

    feature: str  # name in data.waveform_feature_names
    label: str  # readable name: panel-c tick, panel-b row
    unit: str  # panel-b unit after ``scale``; "" when dimensionless
    scale: float  # panel-b display units per model-space unit


# Panels b and c, in this order. Values are model-space features (the max-abs normalised
# waveforms the model sees), so the slopes are in normalised amplitude per time, not volts.
PANEL_FEATURES = (
    PanelFeature("spike_width_secs", "Spike width", "ms", 1e3),
    PanelFeature("peak_to_trough_ratio_log", "Peak/trough ratio (log)", "", 1.0),
    PanelFeature("depolarisation_slope", "Depolarization slope", "norm. amp./ms", 1e-3),
    PanelFeature("repolarisation_slope", "Repolarization slope", "norm. amp./ms", 1e-3),
)


def panel_feature_indices(data) -> np.ndarray:
    """Indices of :data:`PANEL_FEATURES` in ``data.waveform_feature_names``, in panel order."""
    names = [str(name) for name in data.waveform_feature_names]
    missing = [f.feature for f in PANEL_FEATURES if f.feature not in names]
    if missing:
        raise KeyError(
            f"Supplementary Fig. 2 shows {missing}, which the unit data does not describe; "
            f"its waveform features are {names}"
        )
    return np.asarray([names.index(f.feature) for f in PANEL_FEATURES], dtype=int)


def _panel_feature(data, findex) -> PanelFeature:
    name = str(data.waveform_feature_names[int(findex)])
    return next(f for f in PANEL_FEATURES if f.feature == name)


def _row_label(feature: PanelFeature) -> str:
    unit = f"\n({feature.unit})" if feature.unit else ""
    return textwrap.fill(feature.label, 16) + unit


def _centred_norm(values, quantiles) -> TwoSlopeNorm:
    """Diverging colour scale centred on the median of ``values``, spanning its quantiles."""
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if len(finite) == 0:
        return TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=1.0)
    lo, hi = (float(q) for q in np.quantile(finite, quantiles))
    center = float(np.median(finite))
    eps = max(abs(center), abs(lo), abs(hi), 1e-12) * 1e-3
    return TwoSlopeNorm(vcenter=center, vmin=min(lo, center - eps), vmax=max(hi, center + eps))


def _panel_label(ax, label):
    ax.text(-0.08, 1.04, label, transform=ax.transAxes, fontweight="bold", ha="right", va="bottom")


def _panel_label_right(fig, y, label, *, x=0.012):
    """Place a panel label at the left side of the figure."""
    fig.text(
        float(x),
        float(y),
        label,
        fontweight="bold",
        ha="left",
        va="bottom",
    )


def _panel_label_figure(fig, ax, label, *, x=None, dy=0.006):
    """Anchor a panel label above its row so layout adjustments preserve it."""
    ax.text(
        -0.075 if x is None else float(x),
        1.015 + float(dy),
        label,
        transform=ax.transAxes,
        fontweight="bold",
        ha="left",
        va="bottom",
        clip_on=False,
    )


# Panel a: (key in reconstruction_examples_all_modalities, column title).
PANEL_A_MODALITIES = (
    ("waveform", "Waveform"),
    ("acg", "ACG"),
    ("stpc", "Pop. coupling"),
)


def _displayed(key, original, reconstruction):
    """The arrays panel a draws: a waveform's channel of largest amplitude (the same channel for
    the reconstruction), the ACG image, the population-coupling trace."""
    original = np.asarray(original, dtype=np.float64)
    reconstruction = np.asarray(reconstruction, dtype=np.float64)
    if key == "waveform":
        rows = np.arange(len(original))
        channel = np.argmax(np.ptp(original, axis=2), axis=1)
        return original[rows, channel], reconstruction[rows, channel]
    return original, reconstruction


def _nmse(original, reconstruction):
    """Per-example mean squared error over the mean squared original."""
    axes = tuple(range(1, original.ndim))
    return np.mean((original - reconstruction) ** 2, axis=axes) / np.maximum(
        np.mean(original**2, axis=axes), 1e-12
    )


def _choose_good_reconstruction_examples(bundle, fig_cfg):
    """Per modality, held-out TEST examples that are faithfully reconstructed and differ in shape.

    For each modality separately, a reproducible pool of TEST units is ranked by the reconstruction
    error of what the panel draws: the mean squared error over signal energy of the signal plus
    that of its first difference along time, so a reconstruction that follows the signal but is
    jagged does not count as faithful; the best ``panel_a_quality_quantile`` are eligible. The
    examples start from the best reconstruction and greedily add the eligible unit whose normalized
    shape is farthest from those already chosen, so each modality shows diverse, visually faithful
    reconstructions.

    Returns:
        dict: modality key -> ``indices``, ``original``, ``reconstruction``, ``nmse`` of its examples.
    """
    data = bundle.data
    cfg = bundle.cfg
    test_ids = np.flatnonzero(np.asarray(data.split) == 2)
    if len(test_ids) == 0:
        raise RuntimeError("No TEST units are available for reconstruction examples.")

    n_pool = min(int(fig_cfg.panel_a_candidate_pool), len(test_ids))
    cand = reconstruction_examples_all_modalities(
        bundle.autoencoder, data, cfg, n_examples=n_pool, seed=int(fig_cfg.seed) + 811
    )
    candidate_ids = np.asarray(cand["indices"])
    q = float(np.clip(fig_cfg.panel_a_quality_quantile, 0.02, 1.0))

    examples = {}
    print("[Supp Fig. 2 panel a] diverse, well-reconstructed TEST units:")
    for key, title in PANEL_A_MODALITIES:
        original, reconstruction = _displayed(key, cand[key], cand[f"{key}_reconstruction"])
        nmse = _nmse(original, reconstruction) + _nmse(
            np.diff(original, axis=-1), np.diff(reconstruction, axis=-1)
        )
        shape = original.reshape(len(original), -1).copy()
        shape -= shape.mean(axis=1, keepdims=True)
        shape /= np.maximum(np.linalg.norm(shape, axis=1, keepdims=True), 1e-12)

        eligible = np.flatnonzero(nmse <= np.quantile(nmse, q))
        n_keep = min(int(fig_cfg.reconstruction_examples_per_modality), len(eligible))
        chosen = [int(eligible[np.argmin(nmse[eligible])])]
        while len(chosen) < n_keep:
            remaining = np.setdiff1d(eligible, chosen)
            distance = np.linalg.norm(
                shape[remaining, None, :] - shape[np.asarray(chosen)][None, :, :], axis=2
            ).min(axis=1)
            chosen.append(int(remaining[np.argmax(distance)]))
        chosen = np.asarray(chosen, dtype=int)
        examples[key] = {
            "indices": candidate_ids[chosen],
            "original": original[chosen],
            "reconstruction": reconstruction[chosen],
            "nmse": nmse[chosen],
        }
        for j, idx in enumerate(chosen):
            print(
                f"  {title} {j + 1}: unit={candidate_ids[idx]}, NMSE={nmse[idx]:.4g} "
                f"(pool median {np.median(nmse):.4g})"
            )
    return examples


def draw_panel_a(fig, spec, examples):
    """Examples chosen per modality; top row observed, bottom row reconstructed."""
    n = min(len(examples[key]["indices"]) for key, _ in PANEL_A_MODALITIES)
    gs = GridSpecFromSubplotSpec(
        2, n * len(PANEL_A_MODALITIES), subplot_spec=spec, hspace=0.22, wspace=0.28
    )
    first = None

    for modality_idx, (key, title) in enumerate(PANEL_A_MODALITIES):
        for ex in range(n):
            col = n * modality_idx + ex
            for row, which in enumerate(("original", "reconstruction")):
                ax = fig.add_subplot(gs[row, col])
                if first is None:
                    first = ax
                values = examples[key][which][ex]
                if key == "acg":
                    ax.imshow(values, aspect="auto", origin="lower", interpolation="nearest")
                else:
                    ax.plot(np.asarray(values).reshape(-1), lw=0.9)
                ax.set_xticks([])
                ax.set_yticks([])
                ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
                if row == 0:
                    ax.set_title(f"{title} {ex + 1}", fontsize=7, pad=2)
                if col == 0:
                    ax.set_ylabel("Original" if row == 0 else "Recon.", fontsize=7)
    _panel_label_figure(fig, first, "a")


def _build_methods(bundle):
    data = bundle.data
    train = data.split == 0
    baselines = {
        "Cosmos Gaussian": RegionalGaussianBaseline(
            bundle.z_scaled, data.cosmos_ids, train, bundle.cfg.region_gaussian_variance_floor
        ),
        "Beryl Gaussian": RegionalGaussianBaseline(
            bundle.z_scaled, data.beryl_ids, train, bundle.cfg.region_gaussian_variance_floor
        ),
        "KDE": SpatialKDEBaseline(bundle.z_scaled, data.xyz_m, train, bundle.cfg),
    }
    return {
        "Cosmos Gaussian": {"method_kind": "cosmos_gaussian", "baseline": baselines["Cosmos Gaussian"]},
        "Beryl Gaussian": {"method_kind": "beryl_gaussian", "baseline": baselines["Beryl Gaussian"]},
        "KDE": {"method_kind": "kde", "baseline": baselines["KDE"]},
        "Conditional GMM": {
            "method_kind": "experimental",
            "gmm": bundle.gmm,
            "conditional_model": bundle.context_model,
        },
        "Conditional + local exemplars": {
            "method_kind": "experimental_knn",
            "gmm": bundle.gmm,
            "conditional_model": bundle.context_model,
            "empirical_decoder": bundle.knn_decoder,
        },
    }


def _central_sagittal_coord_um(data, step_um):
    test_x_um = np.asarray(data.xyz_m[data.split == 2, 0], float) * 1e6
    # Median sampled hemisphere is more informative than the empty midline.
    return float(np.round(np.median(test_x_um) / float(step_um)) * float(step_um))


def _empty_atlas(ax, ba, coord_um):
    plot_points_on_slice(
        np.empty((0, 3)),
        values=None,
        coord=float(coord_um),
        slice="sagittal",
        mapping="Cosmos",
        background="boundary",
        show_cbar=False,
        aggr="mean",
        fwhm=0,
        brain_atlas=ba,
        ax=ax,
    )


def _observed_test_feature_data(data, cfg, feature_indices, coord_um, voxel_um, min_units):
    """Return held-out observations as voxel means, over the brain and across the slice.

    TEST units are pooled in cubes of ``voxel_um`` centred on the multiples of ``voxel_um`` (the
    grid of the model maps); a cube with at least ``min_units`` units contributes its mean. All
    such cubes set the colour scale (``bin_means``); the ones centred on the sagittal slice are
    shown (``xyz_m`` at their centres, ``features``). The per-unit TEST values
    (``all_test_features``) feed the distribution diagnostics.
    """
    test = np.asarray(data.split) == 2
    xyz_m = np.asarray(data.xyz_m, dtype=float)
    # This is the same canonical feature loader used by the unit-model
    # visualizations. It applies the model's feature ordering, sign conventions,
    # units and transformations before indices are selected.
    all_features = get_model_space_waveform_features(data, cfg)
    features = np.asarray(all_features, dtype=float)[:, feature_indices]
    use = test & np.all(np.isfinite(xyz_m), axis=1)
    cube, inv, count = np.unique(
        voxel_ids(xyz_m[use], voxel_um),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    inv = inv.ravel()
    means = np.column_stack(
        [np.bincount(inv, features[use, j]) / count for j in range(features.shape[1])]
    )
    keep = count >= int(min_units)
    in_slice = keep & (cube[:, 0] == int(np.round(float(coord_um) / float(voxel_um))))
    centres_m = cube[in_slice] * float(voxel_um) * 1e-6
    centres_m[:, 0] = float(coord_um) * 1e-6
    pids = np.asarray(data.pids)[use][np.isin(inv, np.flatnonzero(in_slice))]
    n_probes = len(np.unique(pids))
    print(
        f"[Supp Fig. 2 panel b] observed TEST {voxel_um:.0f} um voxels with >= {min_units} units: "
        f"{int(keep.sum())} (colour scale), {int(in_slice.sum())} on the slice "
        f"({n_probes} probes)"
    )
    return {
        "xyz_m": centres_m,
        "features": means[in_slice],
        "bin_means": means[keep],
        "all_test_features": features[test],
        "pids": pids,
        "n_probes": n_probes,
    }


def _points_per_um(ax):
    """Display points per micrometre of an atlas-slice axes, after its equal aspect is applied."""
    ax.apply_aspect()
    x0, x1 = ax.get_xlim()
    return ax.get_window_extent().width * 72.0 / ax.figure.dpi / abs(x1 - x0)


def _size_voxel_markers(markers):
    """Set scatter marker sizes in micrometres: ``(collection, ax, diameter_um)`` triplets.

    Called once the figure layout is final, so a model voxel's square spans exactly one grid step.
    """
    for collection, ax, diameter_um in markers:
        collection.set_sizes([(diameter_um * _points_per_um(ax)) ** 2])


def draw_panel_b(fig, spec, bundle, methods, feature_indices, fig_cfg):
    """Returns the per-method predictions and the scatter markers to size once laid out."""
    data = bundle.data
    # The model maps are predicted on the figure's voxel grid.
    cfg = copy.copy(bundle.cfg)
    cfg.diagnostic_voxel_size_um = float(fig_cfg.voxel_um)
    ba = AllenAtlas()
    coord_um = _central_sagittal_coord_um(data, fig_cfg.voxel_um)

    predictions = {}
    for name in METHOD_ORDER:
        spec_m = methods[name]
        predictions[name] = publication_feature_slice_data(
            bundle.autoencoder,
            data,
            bundle.latent_scaler,
            cfg,
            feature_indices=feature_indices,
            method_kind=spec_m["method_kind"],
            sagittal_coord_um=coord_um,
            gmm=spec_m.get("gmm"),
            conditional_model=spec_m.get("conditional_model"),
            baseline=spec_m.get("baseline"),
            empirical_decoder=spec_m.get("empirical_decoder"),
        )

    observed = _observed_test_feature_data(
        data,
        cfg,
        feature_indices,
        coord_um,
        fig_cfg.voxel_um,
        fig_cfg.min_units_per_voxel,
    )
    predictions = {"Observed TEST": observed, **predictions}

    # One narrow extra column holds each row's colour bar.
    gs = GridSpecFromSubplotSpec(
        len(feature_indices),
        len(PANEL_B_COLUMN_ORDER) + 1,
        subplot_spec=spec,
        width_ratios=[1.0] * len(PANEL_B_COLUMN_ORDER) + [0.12],
        hspace=0.08,
        wspace=0.05,
    )
    first = None
    markers = []

    for row, findex in enumerate(feature_indices):
        feature = _panel_feature(data, findex)
        # The observed spatial signal is the reference scale: every method and the observed
        # slice share one diverging colour scale per feature, spanning the observed TEST
        # voxel means and centred on their median.
        norm = _centred_norm(
            np.asarray(observed["bin_means"][:, row], dtype=float) * feature.scale,
            fig_cfg.panel_b_color_quantiles,
        )
        for col, name in enumerate(PANEL_B_COLUMN_ORDER):
            ax = fig.add_subplot(gs[row, col])
            if first is None:
                first = ax

            payload = predictions[name]
            xyz_um = payload["xyz_m"] * 1e6
            values = np.asarray(payload["features"][:, row], dtype=float) * feature.scale

            _empty_atlas(ax, ba, coord_um)
            # Model voxels are squares filling the grid (sized once laid out); observed voxels are
            # dots of a fixed size.
            observed_column = name == "Observed TEST"
            collection = ax.scatter(
                xyz_um[:, 1],
                xyz_um[:, 2],
                c=values,
                cmap=fig_cfg.panel_b_cmap,
                norm=norm,
                s=float(fig_cfg.panel_b_dot_diameter_pt) ** 2,
                marker="o" if observed_column else "s",
                linewidths=0,
                rasterized=True,
                zorder=3,
            )
            if not observed_column:
                markers.append((collection, ax, float(fig_cfg.voxel_um)))
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])

            if row == 0:
                title = textwrap.fill(name, 18)
                if observed_column:
                    title = (
                        f"Observed TEST probes\n(n={payload['n_probes']}, "
                        f"{fig_cfg.voxel_um:.0f} µm voxels)"
                    )
                ax.set_title(title, fontsize=6.5, pad=2)
            if col == 0:
                ax.set_ylabel(_row_label(feature), fontsize=6.5)

        # Compact colour bar right of the row: the scale's low quantile, median and high quantile.
        cell = fig.add_subplot(gs[row, len(PANEL_B_COLUMN_ORDER)])
        cell.axis("off")
        cax = cell.inset_axes([0.0, 0.12, 0.35, 0.76])
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=fig_cfg.panel_b_cmap), cax=cax)
        cbar.set_ticks([norm.vmin, norm.vcenter, norm.vmax])
        cbar.ax.tick_params(labelsize=5.5, length=2, pad=1)
        cbar.ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3g"))
        if feature.unit:
            cbar.set_label(feature.unit, fontsize=5.5, labelpad=1)

    # Above the first column's two-line title (offset in points, so it clears the title whatever
    # the row height); at a fixed axes fraction it overlapped "Observed TEST probes".
    first.annotate(
        f"Sagittal slice: ML={coord_um:.0f} µm",
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(0.0, 22.0),
        textcoords="offset points",
        fontsize=6.5,
        ha="left",
        va="bottom",
    )
    _panel_label_figure(fig, first, "b", dy=0.025)
    return predictions, markers


def draw_panel_c(fig, ax, nll_mean, nll_se, feature_names, voxel_um):
    """Held-out voxel-conditional feature NLL: features on x, methods as grouped bars.

    ``nll_mean`` / ``nll_se``: method -> per-feature mean over TEST units and its probe-clustered
    standard error. ``feature_names`` are the tick labels (the readable :data:`PANEL_FEATURES`
    labels).
    """
    methods = list(METHOD_ORDER)
    feature_names = list(feature_names)

    n_features = len(feature_names)
    n_methods = len(methods)
    if n_features == 0:
        raise ValueError("No features were provided for panel c.")

    x = np.arange(n_features, dtype=float)
    group_width = 0.84
    bar_width = group_width / max(n_methods, 1)
    offsets = (
        np.arange(n_methods, dtype=float)
        - (n_methods - 1) / 2.0
    ) * bar_width

    colors = plt.cm.tab10(
        np.linspace(0, 1, max(n_methods, 3))
    )[:n_methods]

    for method_idx, method_name in enumerate(methods):
        ax.bar(
            x + offsets[method_idx],
            np.asarray(nll_mean[method_name], dtype=float),
            width=0.92 * bar_width,
            yerr=np.asarray(nll_se[method_name], dtype=float),
            error_kw=dict(elinewidth=0.6, capsize=0, ecolor="black"),
            label=method_name,
            color=colors[method_idx],
            edgecolor="none",
        )

    ax.set_xticks(
        x,
        feature_names,
        rotation=22,
        ha="right",
    )
    ax.set_ylabel(f"Held-out NLL\n({voxel_um:.0f} µm voxels)")

    # One row above the axes, clear of the tallest bars.
    ax.legend(
        frameon=False,
        ncol=len(methods),
        fontsize=5.8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        borderaxespad=0.0,
        columnspacing=1.0,
        handletextpad=0.4,
    )

    ax.spines[["top", "right"]].set_visible(False)
    _panel_label_figure(fig, ax, "c", dy=0.025)


def _temporary_scale_diagnostics(predictions, feature_indices, feature_names, fig_cfg):
    """Compare every predicted marginal with the correctly loaded TEST marginal."""
    outdir = Path(fig_cfg.diagnostics_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    rows = []
    for row, (fidx, fname) in enumerate(zip(feature_indices, feature_names)):
        observed = np.asarray(predictions["Observed TEST"]["all_test_features"][:, row], float)
        observed = observed[np.isfinite(observed)]
        obs_q25, obs_median, obs_q75 = np.quantile(observed, [.25, .5, .75])
        obs_iqr = max(float(obs_q75 - obs_q25), 1e-12)
        obs_std = max(float(np.std(observed)), 1e-12)
        for method in PANEL_B_COLUMN_ORDER:
            source_key = "all_test_features" if method == "Observed TEST" else "features"
            x = np.asarray(predictions[method][source_key][:, row], float)
            x = x[np.isfinite(x)]
            if not len(x):
                continue
            q01, q05, q25, q50, q75, q95, q99 = np.quantile(x, [.01,.05,.25,.5,.75,.95,.99])
            iqr = q75-q25
            central90 = q95-q05
            tail_span = q99-q01
            rows.append([
                fname, method, len(x), np.mean(x), np.std(x), q01, q05, q25,
                q50, q75, q95, q99, iqr, central90, tail_span,
                tail_span / max(iqr, 1e-12), np.std(x) / obs_std,
                iqr / obs_iqr, (q50 - obs_median) / obs_iqr,
                (
                    "too_narrow" if iqr / obs_iqr < 0.5 else
                    "too_wide" if iqr / obs_iqr > 2.0 else
                    "shifted" if abs((q50 - obs_median) / obs_iqr) > 1.0 else
                    "approximately_calibrated"
                ),
            ])
    header = (
        "feature,method,n,mean,std,q01,q05,q25,median,q75,q95,q99,iqr,"
        "central90,tail_span_q99_q01,tail_to_iqr,std_ratio_to_test,"
        "iqr_ratio_to_test,median_shift_in_test_iqr,scale_flag"
    )
    path = outdir / "panel_b_scale_diagnostics.csv"
    with path.open("w", encoding="utf8") as f:
        f.write(header+"\n")
        for r in rows:
            f.write(",".join(map(str,r))+"\n")
    print(f"[TEMP diagnostics] panel-b scale statistics: {path}")
    for fname in feature_names:
        print(f"\n[Panel b scale] {fname}")
        for r in rows:
            if r[0] == fname:
                print(f"  {r[1]:20s} std={r[4]:.4g} IQR={r[12]:.4g} "
                      f"std/test={r[16]:.2f} IQR/test={r[17]:.2f} "
                      f"median shift={r[18]:+.2f} test-IQR")

    # Compact calibration view: 0 means the predicted and TEST widths match.
    model_rows = [r for r in rows if r[1] != "Observed TEST"]
    matrix_sd = np.full((len(METHOD_ORDER), len(feature_names)), np.nan)
    matrix_shift = np.full_like(matrix_sd, np.nan)
    for r in model_rows:
        i = METHOD_ORDER.index(r[1])
        j = list(feature_names).index(r[0])
        matrix_sd[i, j] = np.log2(max(float(r[16]), 1e-12))
        matrix_shift[i, j] = abs(float(r[18]))

    fig, axes = plt.subplots(2, 1, figsize=(max(7, 1.25 * len(feature_names)), 5.2))
    for ax, matrix, title, cmap, vmin, vmax in [
        (axes[0], matrix_sd, "Predicted width relative to TEST (log2 SD ratio)", "coolwarm", -3, 3),
        (axes[1], matrix_shift, "Absolute median error (TEST IQR units)", "magma", 0, None),
    ]:
        im = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_yticks(np.arange(len(METHOD_ORDER)), METHOD_ORDER)
        ax.set_xticks(np.arange(len(feature_names)), feature_names, rotation=25, ha="right")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=.8)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                if np.isfinite(matrix[i, j]):
                    ax.text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", fontsize=6)
    fig.tight_layout()
    fig.savefig(outdir / "panel_b_scale_calibration.pdf", dpi=250)
    plt.close(fig)


def _temporary_nll_sign_diagnostics(nll, feature_names):
    """TEMP: explain negative differential NLL values in panel c."""
    print("\n[TEMP diagnostics] Panel-c NLL sign check")
    print("  Continuous-density NLL is -log p(x); it can be negative whenever density p(x) > 1.")
    for j, fname in enumerate(feature_names):
        vals = {m: float(np.asarray(nll[m])[j]) for m in METHOD_ORDER}
        print(f"  {fname}: " + ", ".join(f"{m}={v:.4f}" for m,v in vals.items()))


def _temporary_region_method_diagnostics(bundle, methods, feature_indices, feature_names, fig_cfg):
    """TEMP: Cosmos-region method comparison using exactly the existing NLL helper.

    Produces (1) regional mean NLL heatmap and CSV, and (2) sampled unit-level
    winner counts per Cosmos region. The latter is intentionally capped because
    calling the existing NLL helper once per unit is expensive.
    """
    data = bundle.data
    outdir = Path(fig_cfg.diagnostics_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    original_split = np.asarray(data.split).copy()
    test_ids = np.flatnonzero(original_split == 2)
    cosmos = np.abs(np.asarray(data.cosmos_ids, dtype=np.int64))
    br = __import__("iblatlas.regions", fromlist=["BrainRegions"]).BrainRegions()
    id_to_acr = {abs(int(i)): str(a) for i,a in zip(br.id, br.acronym)}
    region_ids, counts = np.unique(cosmos[test_ids], return_counts=True)
    order = np.argsort(counts)[::-1]
    region_ids = region_ids[order]
    region_names = [id_to_acr.get(int(r), str(int(r))) for r in region_ids]

    regional = np.full((len(METHOD_ORDER), len(region_ids)), np.nan)
    winners = np.zeros((len(METHOD_ORDER), len(region_ids)), dtype=int)
    evaluated = np.zeros(len(region_ids), dtype=int)
    rng = np.random.default_rng(int(fig_cfg.seed)+404)

    try:
        for c, rid in enumerate(region_ids):
            ids = test_ids[cosmos[test_ids] == rid]
            # Regional aggregate: train unchanged, TEST restricted to this region.
            tmp = original_split.copy()
            tmp[(original_split == 2)] = 1
            tmp[ids] = 2
            data.split = tmp
            reg_nll = feature_nll_comparison(
                bundle.autoencoder, data, bundle.z_scaled, bundle.latent_scaler, bundle.cfg,
                feature_indices=feature_indices, methods=methods,
                samples_per_test_unit=int(fig_cfg.region_diagnostic_samples_per_unit),
            )
            for m, method in enumerate(METHOD_ORDER):
                regional[m,c] = float(np.nanmean(np.asarray(reg_nll[method], float)))

            # Unit-level winner counts, sampled for runtime.
            use = ids if len(ids) <= fig_cfg.region_diagnostic_max_units else rng.choice(
                ids, int(fig_cfg.region_diagnostic_max_units), replace=False)
            for uid in use:
                tmp = original_split.copy()
                tmp[(original_split == 2)] = 1
                tmp[int(uid)] = 2
                data.split = tmp
                one = feature_nll_comparison(
                    bundle.autoencoder, data, bundle.z_scaled, bundle.latent_scaler, bundle.cfg,
                    feature_indices=feature_indices, methods=methods,
                    samples_per_test_unit=int(fig_cfg.region_diagnostic_samples_per_unit),
                )
                scores = np.asarray([np.nanmean(np.asarray(one[m],float)) for m in METHOD_ORDER])
                if np.any(np.isfinite(scores)):
                    winners[int(np.nanargmin(scores)), c] += 1
                    evaluated[c] += 1
    finally:
        data.split = original_split

    # CSVs
    with (outdir/"cosmos_region_mean_nll.csv").open("w",encoding="utf8") as f:
        f.write("method,"+",".join(region_names)+"\n")
        for m, method in enumerate(METHOD_ORDER):
            f.write(method+","+",".join(map(str,regional[m]))+"\n")
    with (outdir/"cosmos_region_unit_winner_counts.csv").open("w",encoding="utf8") as f:
        f.write("method,"+",".join(region_names)+"\n")
        for m, method in enumerate(METHOD_ORDER):
            f.write(method+","+",".join(map(str,winners[m]))+"\n")

    # Heatmaps
    for matrix, title, fname, fmt in [
        (regional, "Mean held-out feature NLL by Cosmos region", "cosmos_region_mean_nll_heatmap.pdf", ".2f"),
        (winners, "Best-method counts by Cosmos region (sampled test units)", "cosmos_region_winner_counts_heatmap.pdf", "d")]:
        fig, ax = plt.subplots(figsize=(max(8, .65*len(region_names)), 3.4))
        im=ax.imshow(matrix, aspect="auto")
        ax.set_yticks(np.arange(len(METHOD_ORDER)), METHOD_ORDER)
        ax.set_xticks(np.arange(len(region_names)), region_names, rotation=60, ha="right")
        ax.set_title(title)
        fig.colorbar(im, ax=ax, shrink=.8)
        if len(region_names) <= 15:
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[1]):
                    val=matrix[i,j]
                    txt = (f"{int(val)}" if fmt=="d" else f"{val:.2f}") if np.isfinite(val) else ""
                    ax.text(j,i,txt,ha="center",va="center",fontsize=6)
        fig.tight_layout(); fig.savefig(outdir/fname, dpi=250); plt.close(fig)
    print(f"[TEMP diagnostics] Cosmos diagnostics written to {outdir}")
    print("[TEMP diagnostics] unit winner counts are based on at most "
          f"{fig_cfg.region_diagnostic_max_units} TEST units/region; see evaluated counts in console.")
    for name,n in zip(region_names,evaluated): print(f"  {name}: n_unit_winner_evaluated={n}")

def _voxel_nll_summary(voxel_nll, feature_names, reference=None):
    """Per-method mean voxel-conditional NLL, its probe-clustered SE, and printed paired contrasts.

    ``reference`` names an extra entry of ``voxel_nll["nll"]`` (not plotted) that is reported too.
    """
    pids = voxel_nll["pids"]
    mean, se = {}, {}
    for name, values in voxel_nll["nll"].items():
        mean[name], se[name] = probe_clustered_mean_se(values, pids)
    best = METHOD_ORDER[-1]
    print()
    print(f"[Supp Fig. 2 panel c] held-out NLL in the unit's voxel (mean +- probe-clustered SE; "
          f"{len(voxel_nll['units'])} TEST units, {len(np.unique(pids))} probes)")
    for name in list(METHOD_ORDER) + ([reference] if reference else []):
        diff_mean, diff_se = probe_clustered_mean_se(
            voxel_nll["nll"][name] - voxel_nll["nll"][best], pids
        )
        print(f"  {name:32s} " + ", ".join(
            f"{f}={m:.3f}+-{s:.3f} (vs {best}: {d:+.3f}+-{e:.3f})"
            for f, m, s, d, e in zip(feature_names, mean[name], se[name], diff_mean, diff_se)
        ))
    return mean, se


def make_supp_figure2(fig_cfg=FigureConfig()):
    figure_style()
    bundle = unit_release(
        fig_cfg.repo_id,
        fig_cfg.vintage,
        prepared_data_dir=fig_cfg.prepared_data_dir,
    )
    data = bundle.data
    cfg = bundle.cfg
    # Seeds the Monte-Carlo feature expectations of the panel-b maps.
    cfg.feature_slice_seed = int(fig_cfg.seed) + 20260831

    examples = _choose_good_reconstruction_examples(
        bundle,
        fig_cfg,
    )
    feature_indices = panel_feature_indices(data)
    feature_names = [
        data.waveform_feature_names[int(i)]
        for i in feature_indices
    ]
    methods = _build_methods(bundle)
    # Scored with a location-agnostic reference that is not plotted: TRAIN units drawn at random.
    scored = dict(methods)
    if fig_cfg.run_diagnostics:
        scored[LOCATION_AGNOSTIC] = {"method_kind": "train_marginal"}
    voxel_nll = voxel_conditional_feature_nll(
        bundle.autoencoder,
        data,
        bundle.latent_scaler,
        cfg,
        feature_indices=feature_indices,
        methods=scored,
        voxel_um=fig_cfg.voxel_um,
        min_units=fig_cfg.min_units_per_voxel,
        samples_per_test_unit=fig_cfg.nll_samples_per_test_unit,
    )
    nll_mean, nll_se = _voxel_nll_summary(
        voxel_nll,
        feature_names,
        reference=LOCATION_AGNOSTIC if fig_cfg.run_diagnostics else None,
    )

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0] * 1.10, 9.4)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.8, 3.65, 1.85], hspace=0.26)
    draw_panel_a(fig, outer[0], examples)
    predictions, markers = draw_panel_b(fig, outer[1], bundle, methods, feature_indices, fig_cfg)
    ax_c = fig.add_subplot(outer[2])
    draw_panel_c(fig, ax_c, nll_mean, nll_se, [f.label for f in PANEL_FEATURES], fig_cfg.voxel_um)

    if fig_cfg.run_diagnostics:
        # The previous panel-c metric, one KDE over all TEST units: it scores only the marginal.
        pooled = feature_nll_comparison(
            bundle.autoencoder,
            data,
            bundle.z_scaled,
            bundle.latent_scaler,
            cfg,
            feature_indices=feature_indices,
            methods=methods,
            samples_per_test_unit=4,
        )
        print()
        print("[TEMP diagnostics] pooled (marginal) NLL, for comparison with panel c:")
        _temporary_nll_sign_diagnostics(pooled, feature_names)
        _temporary_scale_diagnostics(predictions, feature_indices, feature_names, fig_cfg)
        _temporary_region_method_diagnostics(bundle, methods, feature_indices, feature_names, fig_cfg)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.98, bottom=0.09)
    _size_voxel_markers(markers)
    fig_cfg.save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_cfg.save_path, dpi=fig_cfg.dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    np.savez_compressed(
        fig_cfg.save_path.with_suffix(".npz"),
        feature_indices=np.asarray(feature_indices, int),
        feature_names=np.asarray(feature_names, dtype="U"),
        method_names=np.asarray(METHOD_ORDER, dtype="U"),
        nll=np.vstack([nll_mean[name] for name in METHOD_ORDER]),
        nll_se=np.vstack([nll_se[name] for name in METHOD_ORDER]),
        voxel_um=np.asarray(float(fig_cfg.voxel_um)),
        scored_units=np.asarray(voxel_nll["units"], int),
        scored_pids=np.asarray(voxel_nll["pids"], dtype="U"),
        scored_voxels=np.asarray(voxel_nll["voxels"], int),
        unit_nll=np.stack([voxel_nll["nll"][name] for name in METHOD_ORDER]),
        **(
            {"unit_nll_location_agnostic": voxel_nll["nll"][LOCATION_AGNOSTIC]}
            if LOCATION_AGNOSTIC in voxel_nll["nll"]
            else {}
        ),
    )
    print(f"saved: {fig_cfg.save_path}")


if __name__ == "__main__":
    make_supp_figure2()
