from __future__ import annotations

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
    publication_feature_slice_data,
    reconstruction_examples_all_modalities,
    get_model_space_waveform_features,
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
    nll_samples_per_test_unit: int = 4
    # Panel-b colour scale: per row, these quantiles of the observed TEST voxel-bin means (cubes of
    # panel_b_bin_um with >= panel_b_min_units_per_bin units), centred on their median -- the
    # spatial signal, not the unit-to-unit spread. The observed column shows the bins crossing the
    # slice.
    panel_b_color_quantiles: tuple[float, float] = (0.02, 0.98)
    panel_b_bin_um: float = 250.0
    panel_b_min_units_per_bin: int = 5
    panel_a_candidate_pool: int = 512
    # TEMPORARY diagnostics. Set False later to disable all extra outputs.
    run_diagnostics: bool = True
    diagnostics_dir: Path = figures_dir / "supp_fig2_diagnostics"
    panel_a_quality_quantile: float = 0.35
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
    PanelFeature("spatial_spread_um", "Spatial spread", "µm", 1.0),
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


def _dominant_trace(waveform):
    waveform = np.asarray(waveform)
    return waveform[int(np.argmax(np.ptp(waveform, axis=1)))]


def _choose_good_reconstruction_examples(bundle, fig_cfg):
    """Choose TEST examples that are both well reconstructed and morphologically diverse.

    We first keep the best-reconstructed fraction of a reproducible candidate pool,
    then greedily maximize distance in a joint waveform/ACG/stPC morphology space.
    This avoids choosing two nearly identical "easy" examples.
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

    pairs = (("waveform", "waveform_reconstruction"),
             ("acg", "acg_reconstruction"),
             ("stpc", "stpc_reconstruction"))
    nmse_cols = []
    morphology = []
    for original_key, reconstruction_key in pairs:
        original = np.asarray(cand[original_key], dtype=np.float32)
        reconstruction = np.asarray(cand[reconstruction_key], dtype=np.float32)
        reduce_axes = tuple(range(1, original.ndim))
        mse = np.mean((original - reconstruction) ** 2, axis=reduce_axes)
        energy = np.mean(original ** 2, axis=reduce_axes)
        nmse_cols.append(mse / np.maximum(energy, 1e-8))

        flat = original.reshape(len(original), -1).astype(np.float64)
        flat -= np.mean(flat, axis=1, keepdims=True)
        flat /= np.maximum(np.linalg.norm(flat, axis=1, keepdims=True), 1e-12)
        # Random projection keeps diversity computation light while preserving shape differences.
        rng = np.random.default_rng(int(fig_cfg.seed) + 991 + len(morphology))
        n_proj = min(24, flat.shape[1])
        proj = rng.normal(size=(flat.shape[1], n_proj)) / np.sqrt(n_proj)
        morphology.append(flat @ proj)

    score = np.mean(np.column_stack(nmse_cols), axis=1)
    q = float(np.clip(fig_cfg.panel_a_quality_quantile, 0.05, 1.0))
    cutoff = np.quantile(score, q)
    eligible = np.flatnonzero(score <= cutoff)
    n_keep = min(int(fig_cfg.reconstruction_examples_per_modality), len(eligible))
    morph = np.column_stack(morphology)
    morph = (morph - np.mean(morph, axis=0, keepdims=True)) / np.maximum(
        np.std(morph, axis=0, keepdims=True), 1e-8
    )

    # Start from the best reconstruction, then choose the most different good example.
    chosen = [int(eligible[np.argmin(score[eligible])])]
    while len(chosen) < n_keep:
        remaining = np.asarray([i for i in eligible if i not in chosen], dtype=int)
        d = np.linalg.norm(morph[remaining, None, :] - morph[np.asarray(chosen)][None, :, :], axis=2)
        min_d = np.min(d, axis=1)
        chosen.append(int(remaining[np.argmax(min_d)]))
    keep = np.asarray(chosen, dtype=int)

    examples = {}
    for key, value in cand.items():
        if key == "indices":
            examples[key] = np.asarray(value)[keep]
        else:
            arr = np.asarray(value)
            examples[key] = arr[keep] if len(arr) == len(candidate_ids) else value

    print("[Supp Fig. 2 panel a] diverse, well-reconstructed TEST units:")
    for j, idx in enumerate(keep):
        print(f"  example {j+1}: unit={candidate_ids[idx]}, mean_NMSE={score[idx]:.4g}, "
              f"per_modality={[float(x[idx]) for x in nmse_cols]}")
    return examples


def draw_panel_a(fig, spec, examples):
    """Two examples per modality; top row observed, bottom row reconstructed."""
    n = min(2, len(examples["indices"]))
    gs = GridSpecFromSubplotSpec(2, 6, subplot_spec=spec, hspace=0.22, wspace=0.28)
    modalities = ["Waveform", "ACG", "stPC"]
    first = None

    for modality_idx, modality in enumerate(modalities):
        for ex in range(n):
            col = 2 * modality_idx + ex
            for row, reconstructed in enumerate((False, True)):
                ax = fig.add_subplot(gs[row, col])
                if first is None:
                    first = ax
                if modality == "Waveform":
                    key = "waveform_reconstruction" if reconstructed else "waveform"
                    ax.plot(_dominant_trace(examples[key][ex]), lw=0.9)
                    ax.set_xticks([])
                    ax.set_yticks([])
                elif modality == "ACG":
                    key = "acg_reconstruction" if reconstructed else "acg"
                    ax.imshow(examples[key][ex], aspect="auto", origin="lower", interpolation="nearest")
                    ax.set_xticks([])
                    ax.set_yticks([])
                else:
                    key = "stpc_reconstruction" if reconstructed else "stpc"
                    ax.plot(np.asarray(examples[key][ex]).reshape(-1), lw=0.9)
                    ax.set_xticks([])
                    ax.set_yticks([])
                ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
                if row == 0:
                    ax.set_title(f"{modality} {ex + 1}", fontsize=7, pad=2)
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


def _observed_test_feature_data(data, cfg, feature_indices, coord_um, bin_um, min_units):
    """Return held-out observations as voxel-bin means, over the brain and across the slice.

    TEST units are pooled in cubes of ``bin_um`` (a grid aligned on multiples of ``bin_um``); a
    cube with at least ``min_units`` units contributes its mean. All such cubes set the colour
    scale (``bin_means``); the ones whose mediolateral range contains the sagittal slice are shown
    (``xyz_m`` at their AP/DV centres, ``features``). The per-unit TEST values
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
        np.floor(xyz_m[use] * 1e6 / float(bin_um)).astype(np.int64),
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    inv = inv.ravel()
    means = np.column_stack(
        [np.bincount(inv, features[use, j]) / count for j in range(features.shape[1])]
    )
    keep = count >= int(min_units)
    in_slice = keep & (cube[:, 0] == np.floor(float(coord_um) / float(bin_um)))
    centres_m = (cube[in_slice] + 0.5) * float(bin_um) * 1e-6
    centres_m[:, 0] = float(coord_um) * 1e-6
    pids = np.asarray(data.pids)[use][np.isin(inv, np.flatnonzero(in_slice))]
    n_probes = len(np.unique(pids))
    print(
        f"[Supp Fig. 2 panel b] observed TEST {bin_um:.0f} um bins with >= {min_units} units: "
        f"{int(keep.sum())} (colour scale), {int(in_slice.sum())} crossing the slice "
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


def draw_panel_b(fig, spec, bundle, methods, feature_indices, fig_cfg):
    data = bundle.data
    cfg = bundle.cfg
    ba = AllenAtlas()
    coord_um = _central_sagittal_coord_um(
        data,
        cfg.diagnostic_voxel_size_um,
    )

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
        fig_cfg.panel_b_bin_um,
        fig_cfg.panel_b_min_units_per_bin,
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

    for row, findex in enumerate(feature_indices):
        feature = _panel_feature(data, findex)
        # The observed spatial signal is the reference scale: every method and the observed
        # slice share one diverging colour scale per feature, spanning the observed TEST
        # voxel-bin means and centred on their median.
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
            # Model voxels are cfg.diagnostic_voxel_size_um squares; observed bins are larger.
            size = 4.0
            if name == "Observed TEST":
                size *= (fig_cfg.panel_b_bin_um / cfg.diagnostic_voxel_size_um) ** 2
            ax.scatter(
                xyz_um[:, 1],
                xyz_um[:, 2],
                c=values,
                cmap="seismic",
                norm=norm,
                s=size,
                marker="s",
                linewidths=0,
                rasterized=True,
                zorder=3,
            )
            ax.set_aspect("equal", adjustable="box")
            ax.set_xticks([])
            ax.set_yticks([])

            if row == 0:
                title = textwrap.fill(name, 18)
                if name == "Observed TEST":
                    title = (
                        f"Observed TEST probes\n(n={payload['n_probes']}, "
                        f"{fig_cfg.panel_b_bin_um:.0f} µm bins)"
                    )
                ax.set_title(title, fontsize=6.5, pad=2)
            if col == 0:
                ax.set_ylabel(_row_label(feature), fontsize=6.5)

        # Compact colour bar right of the row: the scale's low quantile, median and high quantile.
        cell = fig.add_subplot(gs[row, len(PANEL_B_COLUMN_ORDER)])
        cell.axis("off")
        cax = cell.inset_axes([0.0, 0.12, 0.35, 0.76])
        cbar = fig.colorbar(ScalarMappable(norm=norm, cmap="seismic"), cax=cax)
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
    return predictions


def draw_panel_c(fig, ax, nll, feature_names):
    """Held-out feature NLL with features on x and methods as grouped bars.

    ``feature_names`` are the tick labels (the readable :data:`PANEL_FEATURES` labels).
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
        values = np.asarray(nll[method_name], dtype=float)

        ax.bar(
            x + offsets[method_idx],
            values,
            width=0.92 * bar_width,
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
    ax.set_ylabel("Held-out feature NLL")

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
    nll = feature_nll_comparison(
        bundle.autoencoder,
        data,
        bundle.z_scaled,
        bundle.latent_scaler,
        cfg,
        feature_indices=feature_indices,
        methods=methods,
        samples_per_test_unit=fig_cfg.nll_samples_per_test_unit,
    )

    fig = double_column_fig()
    fig.set_size_inches(fig.get_size_inches()[0] * 1.10, 9.8)
    outer = fig.add_gridspec(3, 1, height_ratios=[1.8, 4.45, 1.85], hspace=0.26)
    draw_panel_a(fig, outer[0], examples)
    predictions = draw_panel_b(fig, outer[1], bundle, methods, feature_indices, fig_cfg)
    ax_c = fig.add_subplot(outer[2])
    draw_panel_c(fig, ax_c, nll, [f.label for f in PANEL_FEATURES])

    if fig_cfg.run_diagnostics:
        _temporary_nll_sign_diagnostics(nll, feature_names)
        _temporary_scale_diagnostics(predictions, feature_indices, feature_names, fig_cfg)
        _temporary_region_method_diagnostics(bundle, methods, feature_indices, feature_names, fig_cfg)

    fig.subplots_adjust(left=0.07, right=0.99, top=0.98, bottom=0.09)
    fig_cfg.save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_cfg.save_path, dpi=fig_cfg.dpi, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    np.savez_compressed(
        fig_cfg.save_path.with_suffix(".npz"),
        feature_indices=np.asarray(feature_indices, int),
        feature_names=np.asarray(feature_names, dtype="U"),
        method_names=np.asarray(METHOD_ORDER, dtype="U"),
        nll=np.vstack([nll[name] for name in METHOD_ORDER]),
    )
    print(f"saved: {fig_cfg.save_path}")


if __name__ == "__main__":
    make_supp_figure2()
