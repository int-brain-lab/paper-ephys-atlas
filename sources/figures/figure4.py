"""Reproduce the paper's figure 4 from this implementation's own artefacts.

Panels:
    c  neurons per Cosmos region, stacked train / val / test      [no compute]
    a  example neurons: probe, waveform, 3D ACG, stPC             [no compute]
    b  one probe: true vs predicted probability, sorted by depth  [needs a run]
    d  ensemble curve, macro-F1 vs #seeds, 4 configs              [needs the grid]
    e  confusion matrix of the PT no-target 5-seed ensemble       [needs the grid]

Panels are independent — run this with --panels c to draw only what is ready.

`void` / `void_fluid` are DROPPED AT PLOT TIME, not at training time. The models
train on all 13 classes (CLASS_MODE="mask_metric", see
sources/training/train_point_transformer.py) because keeping
those neurons is worth ~3 points of macro-F1 on the real regions; they are simply
not shown, matching the figure's 11 classes. Nothing is retrained for the figure.

Usage (detached, survives an SSH drop):

    setsid nohup .venv/bin/python -u sources/figures/figure4.py --panels c \\
        > fig4.log 2>&1 < /dev/null &
"""

# %% imports
import argparse
import logging
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # headless: no display on a detached run
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# %% configuration
# Same env-var names as sources/training/train_point_transformer.py.
DATA = Path(os.environ.get(
    "PT_DATA_DIR", "/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data"))
CELL_AGG_DIR = Path(os.environ.get(
    "PT_CELL_AGG_DIR",
    "/home/pranavrai/ea_active/ibl_neuropixel_brainwide_01/cells_aggregates"))
SPLIT_DIR = Path(os.environ.get("PT_SPLIT_DIR", DATA / "splits_dir"))
CHANNELS_PQT = Path(os.environ.get(
    "PT_CHANNELS_PQT", DATA / "ea_active/2026_W37/agg_full/channels.pqt"))
FIG_DIR = Path(os.environ.get("PT_FIG_DIR", DATA / "fig4"))

SWEEP_DIR = Path(os.environ.get("PT_SWEEP_DIR", DATA / "pt_fig4_sweep"))
SEEDS = (42, 43, 44, 45, 46)

# Shown in the figure; void/void_fluid are excluded here and nowhere else.
HIDDEN = ("void", "void_fluid")

# "brain-10": the scoring set for panels d and e. root is excluded because it is
# the Allen leftover bucket, void/void_fluid because they are localisation
# artefacts the model never predicts correctly (0 of 33 on test). The models are
# trained on all 13 regardless — this is a reporting choice, not a data one.
SCORE_EXCLUDE = ("root",) + HIDDEN

# Panel-d styling, following the published figure: PT red, MLP blue, +target
# solid, no-target dashed.
CONFIG_STYLE = {
    "pt_target":    ("PT + target_loc",  "#d62728", "-"),
    "pt_notarget":  ("PT no target",     "#d62728", "--"),
    "mlp_target":   ("MLP + target_loc", "#1f77b4", "-"),
    "mlp_notarget": ("MLP no target",    "#1f77b4", "--"),
}

# Panel-c colours, eyeballed from the published figure so the two are easy to
# lay side by side.
# Every region must be distinguishable: the published figure reuses green for
# Isocortex/CTXsp and red for TH/HY, which is fine there but collides in panels b
# and e where both members of each pair appear side by side. CTXsp and HY are
# shifted to a yellow-green and a dark red respectively.
REGION_COLOURS = {
    "Isocortex": "#5ec962", "TH": "#f2645a", "MB": "#e050c8", "HB": "#fa9284",
    "CB": "#7fd4f5", "CNU": "#6bb6e8", "HPF": "#4fa86b", "root": "#9a9a9a",
    "OLF": "#7fd0c0", "CTXsp": "#b5cc2f", "HY": "#a02c2c",
}


# %% shared loading
def load_labels_and_splits() -> tuple[dict, np.ndarray, dict]:
    """Rebuild label2idx, per-neuron labels and the split row indices.

    Deliberately re-derived here rather than imported from
    train_point_transformer.py: importing that module runs its smoke tests and
    builds a 3.7 GB soft-label volume, none of which a figure needs. The logic
    below mirrors it exactly — coordinates through ClassifierAtlas, then
    id2acronym, which preserves array length where acronym2acronym would not.

    Returns:
        (label2idx, labels over all good rows, {split: row indices}).
    """
    from ephysatlas.anatomy import ClassifierAtlas

    atlas = ClassifierAtlas()
    good = pd.read_parquet(CELL_AGG_DIR / "clusters_good.table.pqt",
                           columns=["pid", "x", "y", "z"])
    acronyms = atlas.regions.id2acronym(
        atlas.get_labels(good[["x", "y", "z"]].values, mode="clip"),
        mapping="Cosmos")
    label2idx = {a: i for i, a in enumerate(sorted(set(acronyms.tolist())))}
    labels = np.array([label2idx[a] for a in acronyms], dtype=np.int64)

    channel_pids = set(pd.read_parquet(CHANNELS_PQT, columns=["x_target"])
                       .index.get_level_values("pid").unique().astype(str))
    usable = set(good["pid"].astype(str).unique()) & channel_pids
    pid_rows = {str(p): r.astype(np.int64)
                for p, r in good.groupby(good["pid"].astype(str)).indices.items()}

    splits = {}
    for name in ("train", "val", "test"):
        pids = sorted(p for p in (SPLIT_DIR / f"{name}.txt").read_text().split()
                      if p in usable)
        splits[name] = np.concatenate([pid_rows[p] for p in pids])
        logger.info("%-5s: %d probes, %d neurons", name, len(pids), len(splits[name]))
    return label2idx, labels, splits


# %% panel c
def panel_c(label2idx: dict, labels: np.ndarray, splits: dict,
            ax: plt.Axes | None = None) -> pd.DataFrame:
    """Neurons per Cosmos region, stacked train / val / test.

    Regions are ordered by total count, as in the published panel. Bars are drawn
    darkest-first (train at the base) so the stack reads the same way.

    Args:
        label2idx: Cosmos acronym -> class index.
        labels: per-neuron class index over all good rows.
        splits: {split name: row indices}.
        ax: axes to draw on; a new figure is made when None.

    Returns:
        The counts table, regions x splits, for inspection.
    """
    idx2label = {v: k for k, v in label2idx.items()}
    counts = pd.DataFrame(
        {s: pd.Series(np.bincount(labels[rows], minlength=len(label2idx)))
         for s, rows in splits.items()})
    counts.index = [idx2label[i] for i in counts.index]
    counts = counts.drop(index=[h for h in HIDDEN if h in counts.index])
    counts = counts.loc[counts.sum(axis=1).sort_values(ascending=False).index]

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    bottom = np.zeros(len(counts))
    # train darkest, test lightest — one hue per region, three alphas.
    for split, alpha in (("train", 1.0), ("val", 0.55), ("test", 0.3)):
        vals = counts[split].values
        ax.bar(counts.index, vals, bottom=bottom, width=0.75,
               color=[REGION_COLOURS.get(r, "#888888") for r in counts.index],
               alpha=alpha, edgecolor="0.35", linewidth=0.5,
               label=split)
        bottom += vals

    ax.set_ylabel("# neurons")
    ax.set_title("Neurons per Cosmos region")
    ax.tick_params(axis="x", rotation=45)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="0.45", alpha=a,
                             edgecolor="0.35") for a in (1.0, 0.55, 0.3)]
    ax.legend(handles, ["train", "val", "test"], frameon=True, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    return counts


# %% ensembling — shared by panels d and e
def load_config_probs(config: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Stack the per-seed test probabilities for one configuration.

    All 20 runs were verified to share an identical neuron ordering (same pids,
    rows and true_labels), so ensembling is a plain array mean — no join needed.
    The assert keeps that true if runs are ever regenerated.

    Args:
        config: e.g. "pt_target"; seeds come from SEEDS.

    Returns:
        (probs [n_seeds, n_neurons, n_classes], true labels, class names).
    """
    probs, true, names = [], None, None
    for seed in SEEDS:
        z = np.load(SWEEP_DIR / f"{config}_s{seed}" / "test_predictions.npz",
                    allow_pickle=True)
        if true is None:
            true, names = z["true_labels"], [str(c) for c in z["class_names"]]
        assert np.array_equal(z["true_labels"], true), f"{config}_s{seed} misaligned"
        probs.append(z["probs"])
    return np.stack(probs), true, names


def macro_f1(pred: np.ndarray, true: np.ndarray, names: list[str],
             exclude: tuple[str, ...]) -> float:
    """Macro-F1 over the classes not named in ``exclude``.

    Recomputed from raw predictions rather than read from test_metrics.json,
    because an ensemble has no metrics file of its own.

    Args:
        pred: predicted class indices.
        true: true class indices.
        names: class index -> acronym.
        exclude: acronyms left out of the average.

    Returns:
        Macro-F1 over the remaining classes that have support.
    """
    n = len(names)
    tp = np.bincount(pred[pred == true], minlength=n).astype(float)
    n_pred = np.bincount(pred, minlength=n).astype(float)
    n_true = np.bincount(true, minlength=n).astype(float)
    f1 = 2 * tp / np.maximum(n_pred + n_true, 1e-8)
    keep = (n_true > 0) & ~np.isin(names, exclude)
    return float(f1[keep].mean())


def ensemble_curve(config: str) -> tuple[dict[int, np.ndarray], np.ndarray]:
    """Macro-F1 for every k-seed ensemble of one configuration.

    For each k, every C(5, k) subset is averaged and scored, giving the mean and
    spread the published panel shows as a point with whiskers. k=1 is the five
    individual runs, which is what the scattered dots are.

    Args:
        config: e.g. "pt_target".

    Returns:
        ({k: scores over all C(5,k) subsets}, the per-seed k=1 scores).
    """
    from itertools import combinations

    probs, true, names = load_config_probs(config)
    scores = {}
    for k in range(1, len(SEEDS) + 1):
        scores[k] = np.array([
            macro_f1(probs[list(idx)].mean(axis=0).argmax(-1), true, names,
                     SCORE_EXCLUDE)
            for idx in combinations(range(len(SEEDS)), k)])
    return scores, scores[1]


# %% panel d
def panel_d(ax: plt.Axes | None = None) -> dict[str, dict]:
    """Macro-F1 (test, brain-10) against the number of seeds in the ensemble.

    Args:
        ax: axes to draw on; a new figure is made when None.

    Returns:
        {config: {k: (mean, std)}} plus the k=1 per-seed scores.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    out = {}
    for config, (label, colour, style) in CONFIG_STYLE.items():
        scores, singles = ensemble_curve(config)
        ks = sorted(scores)
        means = [scores[k].mean() for k in ks]
        stds = [scores[k].std() for k in ks]
        ax.errorbar(ks, means, yerr=stds, color=colour, linestyle=style,
                    marker="o", markersize=4, capsize=3, linewidth=1.5,
                    label=label)
        # Individual seeds at k=1, jittered so they do not overplot.
        ax.scatter(np.full(len(singles), 1) + np.linspace(-0.08, 0.08, len(singles)),
                   singles, color=colour, alpha=0.35, s=18, zorder=1)
        ax.annotate(f"{means[-1]:.3f}", (ks[-1], means[-1]),
                    textcoords="offset points", xytext=(6, 0), color=colour,
                    fontweight="bold", fontsize=9, va="center")
        out[config] = {"mean": dict(zip(ks, means)), "std": dict(zip(ks, stds)),
                       "singles": singles.tolist()}
        logger.info("%-14s k=1 %.4f+-%.4f   k=5 %.4f",
                    config, means[0], stds[0], means[-1])

    ax.set_xlabel("# seeds in ensemble (dots at k=1: single-seed runs)")
    ax.set_ylabel("Macro-F1 (test, brain-10)")
    ax.set_title("5-seed baselines — test F1 (excl. root)")
    ax.set_xticks(list(range(1, len(SEEDS) + 1)))
    ax.set_xlim(0.8, len(SEEDS) + 0.45)
    ax.legend(frameon=True, fontsize=8, loc="center right")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.spines[["top", "right"]].set_visible(False)
    return out


# %% panel a
def panel_a(pid: str | None = None, n_examples: int = 10,
            fig: plt.Figure | None = None, subplot_spec=None) -> list[int]:
    """Example neurons: probe position, raw waveform, 3D ACG and stPC.

    Reads the memmaps DIRECTLY, bypassing the training transforms, because this
    panel shows the inputs as they are rather than as the model sees them:

      * waveforms stay in VOLTS (plotted as uV) — no normalize_waveforms, which
        divides out amplitude, and no peak_align_waveforms
      * ACGs keep all 201 lag bins — half_acg would drop the symmetric half that
        makes the heatmaps readable

    Args:
        pid: probe to sample from; defaults to the panel-b probe so the two
            panels describe the same insertion.
        n_examples: how many neurons to show, spread over the probe's depth.
        fig: figure to draw on; a new one is made when None.

    Returns:
        The good-row indices of the neurons drawn.
    """
    from ephysatlas.anatomy import ClassifierAtlas

    good = pd.read_parquet(CELL_AGG_DIR / "clusters_good.table.pqt",
                           columns=["pid", "cluster_id", "lateral_um", "axial_um",
                                    "x", "y", "z"])
    all_clusters = pd.read_parquet(CELL_AGG_DIR / "clusters.table.pqt",
                                   columns=["pid", "cluster_id"])
    good_to_clusters = good.merge(
        all_clusters.assign(_row=np.arange(len(all_clusters))),
        on=["pid", "cluster_id"], how="left")["_row"].to_numpy(np.int64)

    if pid is None:
        z = np.load(SWEEP_DIR / f"pt_target_s{SEEDS[0]}" / "test_predictions.npz",
                    allow_pickle=True)
        pid = str(z["pids"][0])
    rows_p = np.where(good["pid"].astype(str).values == pid)[0]

    atlas = ClassifierAtlas()
    acr = atlas.regions.id2acronym(
        atlas.get_labels(good.iloc[rows_p][["x", "y", "z"]].values, mode="clip"),
        mapping="Cosmos")

    depth = good["axial_um"].values[rows_p]
    order = np.argsort(depth)
    pick = order[np.linspace(0, len(order) - 1, n_examples).astype(int)]
    sel = rows_p[pick]

    wvf = np.load(CELL_AGG_DIR / "clusters.waveforms_peak.npy", mmap_mode="r")
    acg = np.load(CELL_AGG_DIR / "clusters.acgs_3d.npy", mmap_mode="r")
    stpc = np.load(CELL_AGG_DIR / "clusters_good.stpc.npy", mmap_mode="r")

    if fig is None:
        fig = plt.figure(figsize=(9, 1.05 * n_examples))
    # Nest into a parent cell when assembling the full figure; otherwise own the
    # whole figure.
    gs = (subplot_spec.subgridspec(n_examples, 4, width_ratios=[0.9, 1, 1, 1],
                                   wspace=0.35, hspace=0.35)
          if subplot_spec is not None else
          fig.add_gridspec(n_examples, 4, width_ratios=[0.9, 1, 1, 1],
                           wspace=0.35, hspace=0.35))

    mine = []                      # only strip ticks from axes THIS panel made
    ax_probe = fig.add_subplot(gs[:, 0])
    ax_probe.scatter(good["lateral_um"].values[rows_p], depth, s=14,
                     c=[REGION_COLOURS.get(a, "#888888") for a in acr],
                     alpha=0.55, edgecolor="none")
    ax_probe.scatter(good["lateral_um"].values[sel], depth[pick], s=55,
                     facecolor="none", edgecolor="black", linewidth=1.1)
    ax_probe.invert_yaxis()
    ax_probe.set_xlim(-5, 70)
    ax_probe.set_xlabel("lateral (um)")
    ax_probe.set_ylabel("depth (um)")
    ax_probe.set_title("Probe", fontsize=9)
    ax_probe.spines[["top", "right"]].set_visible(False)

    for k, row in enumerate(sel):
        crow = good_to_clusters[row]
        colour = REGION_COLOURS.get(acr[pick[k]], "#888888")

        ax = fig.add_subplot(gs[k, 1]); mine.append(ax)
        ax.plot(np.asarray(wvf[crow], np.float32) * 1e6, color=colour, lw=1.0)
        ax.set_ylabel(acr[pick[k]], color=colour, fontsize=8, fontweight="bold")
        if k == 0:
            ax.set_title("Waveform (uV)", fontsize=9)

        ax = fig.add_subplot(gs[k, 2]); mine.append(ax)
        a = np.asarray(acg[crow], np.float32)
        # Per-neuron normalisation, as the published colourbar states.
        ax.imshow(a / max(a.max(), 1e-9), aspect="auto", cmap="viridis",
                  vmin=0, vmax=1, origin="lower")
        if k == 0:
            ax.set_title("3D ACG", fontsize=9)

        ax = fig.add_subplot(gs[k, 3]); mine.append(ax)
        ax.plot(np.asarray(stpc[row], np.float32), color=colour, lw=0.8)
        if k == 0:
            ax.set_title("stPC", fontsize=9)

    for ax in mine:
        ax.set_xticks([])
        ax.set_yticks([])
    logger.info("panel a: pid=%s  %d of %d neurons  regions=%s",
                pid, len(sel), len(rows_p), sorted(set(acr[pick].tolist())))
    return sel.tolist()


# %% panel b
def panel_b(config: str = "pt_target", pid: str | None = None,
            axes: tuple[plt.Axes, plt.Axes, plt.Axes] | None = None,
            legend_inside: bool = False) -> str:
    """One probe: its layout, the true region per neuron, and predicted probabilities.

    Three columns, as in the published panel: the probe's channel layout with
    neurons coloured by true region; a thin strip of true labels; and stacked
    horizontal probability bars, with a red x marking each misclassified neuron.
    Everything is sorted by depth, so the vertical axis reads as the insertion.

    Args:
        config: which run's predictions to show (a single seed, not an ensemble —
            the panel illustrates one model's output).
        pid: probe to draw; when None, the test probe spanning the most regions
            is chosen, which is what makes the panel informative.
        axes: (probe, true, predicted) axes; a new figure is made when None.

    Returns:
        The pid actually drawn.
    """
    z = np.load(SWEEP_DIR / f"{config}_s{SEEDS[0]}" / "test_predictions.npz",
                allow_pickle=True)
    names = [str(c) for c in z["class_names"]]
    pids, rows, true, probs = z["pids"], z["rows"], z["true_labels"], z["probs"]

    if pid is None:
        pid = max(set(pids.tolist()),
                  key=lambda p: (len(set(true[pids == p].tolist())),
                                 (pids == p).sum()))
    m = pids == pid
    rows_p, true_p, probs_p = rows[m], true[m], probs[m]

    geom = pd.read_parquet(CELL_AGG_DIR / "clusters_good.table.pqt",
                           columns=["lateral_um", "axial_um"])
    lat = geom["lateral_um"].values[rows_p]
    depth = geom["axial_um"].values[rows_p]

    order = np.argsort(depth)              # shallow at top, as in the figure
    lat, depth = lat[order], depth[order]
    true_p, probs_p = true_p[order], probs_p[order]
    pred_p = probs_p.argmax(-1)
    colours = [REGION_COLOURS.get(n, "#888888") for n in names]

    if axes is None:
        _, axes = plt.subplots(1, 3, figsize=(9, 6),
                               gridspec_kw={"width_ratios": [1, 0.35, 3]})
    ax_probe, ax_true, ax_pred = axes
    y = np.arange(len(true_p))

    ax_probe.scatter(lat, depth, c=[colours[t] for t in true_p], s=22,
                     edgecolor="0.3", linewidth=0.3)
    ax_probe.set_xlim(-10, 70)
    ax_probe.invert_yaxis()
    ax_probe.set_xlabel("lateral (um)")
    ax_probe.set_ylabel("depth along probe (um)")
    ax_probe.set_title(f"{pid[:8]}...\n{len(true_p)} neurons", fontsize=8)
    ax_probe.spines[["top", "right"]].set_visible(False)

    ax_true.barh(y, np.ones(len(y)), height=1.0,
                 color=[colours[t] for t in true_p])
    ax_true.set_title("True", fontsize=9)
    ax_true.set_xticks([])
    ax_true.set_ylim(len(y) - 0.5, -0.5)
    ax_true.set_yticks([])

    left = np.zeros(len(y))
    for c in range(len(names)):
        ax_pred.barh(y, probs_p[:, c], left=left, height=1.0, color=colours[c])
        left += probs_p[:, c]
    wrong = np.where(pred_p != true_p)[0]
    ax_pred.scatter(np.full(len(wrong), 1.03), wrong, marker="x", color="red",
                    s=18, linewidth=1.2, clip_on=False)
    ax_pred.set_xlim(0, 1)
    ax_pred.set_ylim(len(y) - 0.5, -0.5)
    ax_pred.set_yticks([])
    ax_pred.set_xlabel("Predicted Probability")
    ax_pred.set_title(f"Predicted  |  x error ({len(wrong)}/{len(y)})", fontsize=9)

    present = sorted(set(true_p.tolist()) | set(pred_p.tolist()))
    # Standalone: park the legend outside, where it covers nothing. Assembled:
    # outside would land on panel c, so put it on the probe axes instead, which
    # has free space to the left of the shank.
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=colours[c]) for c in present]
    txt = [names[c] for c in present]
    if legend_inside:
        ax_probe.legend(handles, txt, fontsize=6, loc="lower left",
                        frameon=True, framealpha=0.9, borderpad=0.4)
    else:
        ax_pred.legend(handles, txt, fontsize=7, loc="upper left",
                       bbox_to_anchor=(1.06, 1.0), frameon=True)
    logger.info("panel b: pid=%s  %d neurons  %d regions  %d errors",
                pid, len(true_p), len(set(true_p.tolist())), len(wrong))
    return pid


# %% panel e
def panel_e(config: str = "pt_notarget", ax: plt.Axes | None = None) -> pd.DataFrame:
    """Row-normalised confusion matrix of one configuration's 5-seed ensemble.

    The published panel shows 11 classes; our models emit 13. The two void rows
    and columns are dropped HERE, at plot time only — the models still train on
    them (see the module docstring). Rows are renormalised AFTER dropping, so each still
    sums to 1: without that, the 18 neurons the model wrongly calls void_fluid
    would silently vanish from their true rows and every row would under-sum.
    Folding the void columns into root was the alternative, but that would
    overstate root's error rate.

    Args:
        config: which configuration to ensemble; the figure uses the PT
            no-target model.
        ax: axes to draw on; a new figure is made when None.

    Returns:
        The plotted matrix, true x predicted, rows summing to 1.
    """
    probs, true, names = load_config_probs(config)
    pred = probs.mean(axis=0).argmax(-1)

    f1_all = macro_f1(pred, true, names, HIDDEN)            # 11 classes, incl. root
    f1_nr = macro_f1(pred, true, names, SCORE_EXCLUDE)      # brain-10

    counts = np.zeros((len(names), len(names)), dtype=np.int64)
    np.add.at(counts, (true, pred), 1)
    cm = pd.DataFrame(counts, index=names, columns=names)

    keep = [n for n in names if n not in HIDDEN]
    cm = cm.loc[keep, keep]
    cm = cm.div(cm.sum(axis=1).replace(0, np.nan), axis=0)   # renormalise rows

    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm.values, cmap="OrRd", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(keep)), keep, rotation=45, ha="right")
    ax.set_yticks(range(len(keep)), keep)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"PT no target ensemble ({len(SEEDS)} seeds)\n"
                 f"macro-F1={f1_all:.3f}   macro-F1(no-root)={f1_nr:.3f}")
    # Annotate only cells the published panel would show; below 0.05 it is noise.
    for i in range(len(keep)):
        for j in range(len(keep)):
            v = cm.values[i, j]
            if v >= 0.05:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else "black")
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    logger.info("%s ensemble: macro-F1=%.4f  macro-F1(no-root)=%.4f",
                config, f1_all, f1_nr)
    logger.info("diagonal: %s",
                {r: round(float(cm.loc[r, r]), 2) for r in keep})
    return cm


# %% full figure
EXAMPLE_PID = "c9fb5e2e-bd92-41d8-8b7e-394005860a1e"


def assemble(label2idx: dict, labels: np.ndarray, splits: dict) -> plt.Figure:
    """Lay all five panels out as one figure, following the published layout.

    a spans the full height on the left; b and c share the top row; d and e the
    bottom. Panels a and b use the same probe, so the left two thirds describe
    one insertion end to end.

    Args:
        label2idx: Cosmos acronym -> class index (panel c).
        labels: per-neuron class index (panel c).
        splits: {split: row indices} (panel c).

    Returns:
        The assembled figure.
    """
    fig = plt.figure(figsize=(23, 14))
    outer = fig.add_gridspec(2, 3, width_ratios=[1.15, 1.35, 1.2],
                             height_ratios=[1.0, 1.0], wspace=0.22, hspace=0.28)

    panel_a(pid=EXAMPLE_PID, fig=fig, subplot_spec=outer[:, 0])

    gs_b = outer[0, 1].subgridspec(1, 3, width_ratios=[1, 0.35, 3], wspace=0.12)
    panel_b(pid=EXAMPLE_PID, legend_inside=True,
            axes=tuple(fig.add_subplot(gs_b[i]) for i in range(3)))

    ax_c = fig.add_subplot(outer[0, 2])
    ax_d = fig.add_subplot(outer[1, 1])
    ax_e = fig.add_subplot(outer[1, 2])
    panel_c(label2idx, labels, splits, ax=ax_c)
    panel_d(ax=ax_d)
    panel_e(ax=ax_e)

    # Letters are anchored to each panel's own axes rather than guessed in figure
    # coordinates, which drifts whenever the figure's aspect ratio changes.
    anchors = {"a": fig.axes[0], "b": fig.axes[1], "c": ax_c, "d": ax_d, "e": ax_e}
    for letter, ax in anchors.items():
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                    xytext=(-42, 26), textcoords="offset points",
                    fontsize=20, fontweight="bold", va="top")
    return fig


# %% entry point
if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--panels", default="c",
                   help="panels to draw, e.g. 'c' or 'abc'; 'all' assembles the full figure (default: c)")
    args = p.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.panels == "all":
        label2idx, labels, splits = load_labels_and_splits()
        fig = assemble(label2idx, labels, splits)
        out = FIG_DIR / "fig4.png"
        fig.savefig(out, dpi=170, bbox_inches="tight")
        logger.info("full figure -> %s", out)
        raise SystemExit(0)

    if "d" in args.panels:
        fig, ax = plt.subplots(figsize=(7, 5))
        panel_d(ax)
        fig.tight_layout()
        out = FIG_DIR / "panel_d.png"
        fig.savefig(out, dpi=200)
        logger.info("panel d -> %s", out)

    if "a" in args.panels:
        fig = plt.figure(figsize=(9, 10.5))
        # Same probe as panel b, so the two panels describe one insertion.
        panel_a(pid="c9fb5e2e-bd92-41d8-8b7e-394005860a1e", fig=fig)
        out = FIG_DIR / "panel_a.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        logger.info("panel a -> %s", out)

    if "b" in args.panels:
        fig, axes = plt.subplots(1, 3, figsize=(10, 6),
                                 gridspec_kw={"width_ratios": [1, 0.35, 3]})
        panel_b(axes=tuple(axes))
        fig.tight_layout()
        out = FIG_DIR / "panel_b.png"
        fig.savefig(out, dpi=200)
        logger.info("panel b -> %s", out)

    if "e" in args.panels:
        fig, ax = plt.subplots(figsize=(7, 6))
        panel_e(ax=ax)
        fig.tight_layout()
        out = FIG_DIR / "panel_e.png"
        fig.savefig(out, dpi=200)
        logger.info("panel e -> %s", out)

    # Panels needing the label/split tables; skipped when only d or e is asked
    # for, since rebuilding them costs a ClassifierAtlas construction.
    if not set(args.panels) & set("ac"):
        raise SystemExit(0)

    label2idx, labels, splits = load_labels_and_splits()
    logger.info("%d classes, %d shown (hiding %s)",
                len(label2idx), len(label2idx) - len(HIDDEN), ", ".join(HIDDEN))

    if "c" in args.panels:
        fig, ax = plt.subplots(figsize=(7, 4))
        counts = panel_c(label2idx, labels, splits, ax)
        fig.tight_layout()
        out = FIG_DIR / "panel_c.png"
        fig.savefig(out, dpi=200)
        logger.info("panel c -> %s", out)
        logger.info("counts (train/val/test):\n%s",
                    counts.to_string() + f"\n{'TOTAL':<11}" +
                    "".join(f"{counts[c].sum():>8}" for c in counts.columns))
