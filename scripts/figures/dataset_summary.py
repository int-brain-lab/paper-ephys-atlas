from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from ibl_style.style import figure_style
from iblatlas.atlas import AllenAtlas
from iblatlas.regions import BrainRegions

import ephysatlas.data

import _neuron_map
from _panel_labels import panel_label, place_panel_labels

# Models are loaded from the Hugging Face Hub through the shared figure helpers (a sibling module).
from _release import (
    release_excluded_pids,
    CHANNEL_MODEL_REPO_ID,
    CHANNEL_MODEL_TAG,
    VINTAGE,
    channel_release,
    check_features,
    data_dir as DATA_DIR,
    figures_dir as FIGURES_DIR,
)
from ephys_atlas.paths import RESULTS_DIR
from ephysatlas.spatial_encoder.utils import (
    FEATURE_LIST,
    LoadInsertionData,
    get_device,
    mirror_xyz_to_left,
)


# -----------------------------------------------------------------------------
# Hugging Face / local release loading
# -----------------------------------------------------------------------------

def load_channel_interpolation_model_from_registry(
    *,
    vintage: str,
    device: torch.device,
    hf_repo_id: Optional[str],
    hf_token: Optional[str] = None,
):
    """
    Load the released channel-level interpolation model for a data vintage from the Hugging Face
    Hub (``hf_repo_id`` at revision ``vintage``), verifying its checksums and feature order.

    Returns
    -------
    model : NeighborInpaintingModel
    release_dir : Path
    release_features : list[str]
    release_config : dict
    """
    release = channel_release(hf_repo_id, CHANNEL_MODEL_TAG, device=device)
    check_features(release.features, FEATURE_LIST)
    model = release.model
    release_dir = release.dir
    release_features = release.features
    release_config = release.config

    print(f"[dataset_summary] loaded channel model vintage={vintage}")
    print(f"[dataset_summary] release directory: {release_dir}")

    return model, release_dir, release_features, release_config



# -----------------------------------------------------------------------------
# Unit-level metadata download / preparation for panel b
# -----------------------------------------------------------------------------

UNIT_PROJECT_DEFAULT = f"ibl_neuropixel_brainwide_01_{VINTAGE}"  # unit tables refreshed for the vintage (refresh_alignments.py)


def _first_existing_column(
    df: pd.DataFrame,
    candidates: list[str],
    *,
    required: bool = True,
) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    if required:
        raise KeyError(
            f"None of these columns exist: {candidates}. "
            f"Available columns include: {list(df.columns)[:80]}"
        )
    return None


def prepare_unit_metadata(
    *,
    root_path: Path,
    cache_dir: Path,
    project: str = UNIT_PROJECT_DEFAULT,
    download: bool = True,
    one_base_url: str = "https://alyx.internationalbrainlab.org",
    overwrite_cache: bool = False,
) -> tuple[Path, Path, Path]:
    """
    Download the cell aggregate metadata needed by the neuron panels of this figure and create
    local ``cosmos.npy``, ``pids.npy`` and ``xyz.npy`` arrays using the same filtering logic
    as the unit-level encoder preparation code.

    Only the small cell metadata are needed here. We intentionally do NOT
    download the large multichannel waveform files or the 3D ACG aggregate,
    because this figure only needs one Cosmos region ID, one PID and one position
    (IBL xyz, m, of the unit's peak channel) per retained unit.

    Filtering matches the unit encoder preparation:
      1. keep clusters with bitwise_fail == 0
      2. remove the insertions the QC filter marks bad for their alignment, AP band or waveforms
      3. remap Allen region IDs to Cosmos region IDs
      4. retain valid, known Cosmos IDs

    Returns
    -------
    cosmos_path, pids_path, xyz_path : Path
        Paths to cached arrays used by ``plot_ephys_atlas_dataset_summary_figure_ibl_style``.
    """
    root_path = Path(root_path).expanduser().resolve()
    cache_dir = Path(cache_dir).expanduser().resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)

    cosmos_path = cache_dir / "cosmos.npy"
    pids_path = cache_dir / "pids.npy"
    xyz_path = cache_dir / "xyz.npy"

    # A cache from before the neuron-location panels has no xyz.npy and is rebuilt.
    if (
        cosmos_path.exists()
        and pids_path.exists()
        and xyz_path.exists()
        and not overwrite_cache
    ):
        cosmos = np.load(cosmos_path, allow_pickle=False)
        pids = np.load(pids_path, allow_pickle=True)
        xyz = np.load(xyz_path, allow_pickle=False)
        if not len(cosmos) == len(pids) == len(xyz):
            raise ValueError(
                "Existing unit cache of the dataset summary figure is inconsistent: "
                f"cosmos.npy has {len(cosmos)} rows, pids.npy {len(pids)} and xyz.npy {len(xyz)}. "
                "Delete the cache or set overwrite_unit_cache=True."
            )
        print(
            f"[dataset_summary] using cached unit metadata: {cache_dir} "
            f"({len(cosmos):,} units)"
        )
        return cosmos_path, pids_path, xyz_path

    path_project = root_path / project
    # The release's own folder of cells_aggregates/, where read_cells_features reads it.
    cells_agg_path = path_project / "cells_aggregates" / ephysatlas.data.CELLS_AGGREGATES_LABEL
    clusters_table_path = cells_agg_path / "clusters.table.pqt"

    # Same small-data download pattern used by the unit encoder preparation.
    if download and not clusters_table_path.exists():
        from one.api import ONE

        print(
            "[dataset_summary] unit metadata not found locally; downloading "
            f"cell aggregates for project={project}"
        )
        one = ONE(base_url=one_base_url)
        ephysatlas.data.download_project_data(
            root_path,
            project=project,
            one=one,
            acg3d=False,
        )

    if not clusters_table_path.exists():
        raise FileNotFoundError(
            "Could not find the unit metadata required for the neuron panels of the dataset summary figure:\n"
            f"  {clusters_table_path}\n\n"
            "Either set download_unit_data=True or point unit_data_root to a "
            "directory containing the downloaded Ephys Atlas cell aggregates."
        )

    data = ephysatlas.data.read_cells_features(path_project)
    if "df_clusters" not in data:
        raise KeyError(
            "read_cells_features() did not return 'df_clusters'. "
            f"Available keys: {sorted(data.keys())}"
        )

    df_clusters = data["df_clusters"]

    if "bitwise_fail" not in df_clusters.columns:
        raise KeyError(
            "Expected df_clusters['bitwise_fail'] so this figure uses the same "
            "good-unit selection as the unit encoder."
        )

    good_mask = df_clusters["bitwise_fail"].to_numpy() == 0
    df_good = df_clusters.iloc[np.flatnonzero(good_mask)].copy()

    pid_col = _first_existing_column(
        df_good,
        ["pid", "probe_insertion", "probe_insertion_id", "insertion_id"],
    )
    atlas_col = _first_existing_column(
        df_good,
        ["atlas_id", "atlas_id_final", "allen_id", "ccf_id"],
    )

    # Match the unit-encoder filtering: the insertions the unit-level release left out.
    excluded = set(release_excluded_pids("unit"))
    keep = ~df_good[pid_col].astype(str).isin(excluded).to_numpy()
    n_removed = int((~keep).sum())
    df_good = df_good.iloc[np.flatnonzero(keep)].copy()
    print(f"[dataset_summary] removed {n_removed:,} good units of insertions the release left out")

    br = BrainRegions()

    atlas_ids = df_good[atlas_col].to_numpy(dtype=np.int64)
    cosmos_ids = br.remap(
        atlas_ids,
        source_map="Allen",
        target_map="Cosmos",
    ).astype(np.int64)

    pids = df_good[pid_col].astype(str).to_numpy()
    xyz = df_good[["x", "y", "z"]].to_numpy(dtype=np.float64)

    # Keep only valid Cosmos IDs, using the same convention as the encoder.
    # Remove root by acronym as well as by ID=1, because the anatomical root
    # can have a different ID depending on the mapping representation.
    known_region_ids = set(map(int, br.id))
    br_acronyms = np.asarray(br.acronym, dtype=str)
    br_ids = np.asarray(br.id, dtype=np.int64)
    root_region_ids = set(
        map(
            int,
            br_ids[np.char.lower(br_acronyms) == "root"],
        )
    )
    root_region_ids.add(1)

    valid = cosmos_ids != 0
    valid &= np.asarray(
        [
            int(region_id) in known_region_ids
            and int(region_id) not in root_region_ids
            for region_id in cosmos_ids
        ],
        dtype=bool,
    )

    cosmos_ids = cosmos_ids[valid]
    pids = pids[valid]
    xyz = xyz[valid]

    np.save(cosmos_path, cosmos_ids.astype(np.int64), allow_pickle=False)
    np.save(pids_path, pids.astype(object), allow_pickle=True)
    np.save(xyz_path, xyz, allow_pickle=False)

    print(
        f"[dataset_summary] prepared unit metadata: {len(cosmos_ids):,} units, "
        f"{len(np.unique(pids)):,} PIDs, "
        f"{len(np.unique(cosmos_ids))} Cosmos regions"
    )
    print(f"[dataset_summary] saved {cosmos_path}")
    print(f"[dataset_summary] saved {pids_path}")
    print(f"[dataset_summary] saved {xyz_path}")

    return cosmos_path, pids_path, xyz_path


# -----------------------------------------------------------------------------
# Plot helpers
# -----------------------------------------------------------------------------

# Keys are the group labels drawn above the heatmap columns, on two lines to fit three columns.
PANEL_C_FEATURE_GROUPS = {
    "Local field potential\nfeatures": [
        "rms_lf",
        "psd_alpha",
        "psd_gamma",
    ],
    "Action potential\nfeatures": [
        "rms_ap",
        "alpha_mean",
        "alpha_std",
    ],
    "Waveform\nfeatures": [
        "spike_width_secs",
        "peak_to_trough_ratio_log",
    ],
}

DISPLAY_FEATURE_NAMES = {
    "rms_lf": "Root mean square\nlocal field potential",
    "psd_alpha": "Alpha-band power\nspectral density",
    "psd_gamma": "Gamma-band power\nspectral density",
    "rms_ap": "Root mean square\naction potential",
    "alpha_mean": "Mean localization\namplitude",
    "alpha_std": "Localization\namplitude SD",
    "spike_width_secs": "Spike width",
    "peak_to_trough_ratio_log": "Peak-to-trough\nratio (log)",
}


# Panel d: distance along the probe of one channel row (Neuropixels 1.0: two channels every
# 20 um), and the length of its scale bar.
CHANNEL_ROW_UM = 10.0
SCALE_BAR_UM = 1000.0
# Panel i: the Cosmos and Beryl region stripes left of the feature columns (in column units; the
# features sit at 0 .. n-1), wide enough for horizontal acronyms such as "Isocortex".
REGION_STRIPE_X = (-2.95, -1.35)
REGION_STRIPE_W = 1.5
REGION_LABEL_PT = 4.2  # font size of the acronyms
REGION_LABEL_PAD_PT = 0.6  # least space between an acronym and the edges of its run
# Panel i: one color scale for both probes, z from -Z_LIMIT to Z_LIMIT (beyond it the color saturates),
# in the colormap the paper uses for every electrophysiological feature (Figure 2c).
Z_LIMIT = 3.0
FEATURE_CMAP = "inferno"
# Panel i: the first probe is the repeated-site insertion with the median LFP power in the dentate gyrus
# (_pick_repeated_site_probe); the second keeps the seeded random draw the panel showed before.
REPEATED_SITE_TAG = "RepeatedSite"  # Alyx dataset tag of the IBL repeated-site insertions
PUBLIC_RELEASES = RESULTS_DIR / "paper_numbers" / "public_release_insertions_2026_11_12.json"
MIN_DG_CHANNELS = 20

# Panels e and g are schematics drawn on a typical voltage scale: LFP components of about 150 uV
# (e) and an AP-band RMS of 10 uV, so that the 4 x RMS detection threshold sits at -40 uV (g).
LFP_SCALE_UV = 150.0
AP_RMS_UV = 10.0

# Row 3 (panels i and j): title height in axes fraction, above the two-line group labels of i.
TITLE_Y_ROW3 = 1.21


def _root_region_ids(
    brain_atlas: AllenAtlas,
) -> set[int]:
    """Every atlas ID whose acronym is 'root' (excluded from every panel of this figure)."""
    acronyms = np.asarray(
        brain_atlas.regions.acronym,
        dtype=str,
    )
    ids = np.asarray(
        brain_atlas.regions.id,
        dtype=np.int64,
    )
    root_ids = set(
        map(
            int,
            ids[np.char.lower(acronyms) == "root"],
        )
    )
    return root_ids


def _is_root_region(
    brain_atlas: AllenAtlas,
    rid: int,
) -> bool:
    return int(rid) in _root_region_ids(brain_atlas)


def _cosmos_region_volumes_mm3(
    brain_atlas: AllenAtlas,
    *,
    mapping: str = "Cosmos",
) -> dict[int, float]:
    """
    The volume (mm³) of each region of ``mapping`` in the Allen atlas, root excluded.

    The volumes are bilateral because Cosmos region IDs are shared across hemispheres.
    """
    brain_atlas.compute_regions_volume()  # per row of brain_atlas.regions
    regions = brain_atlas.regions
    volumes = np.bincount(regions.mappings[mapping], weights=regions.volume, minlength=len(regions.id))
    return {
        int(regions.id[i]): float(v)
        for i, v in enumerate(volumes)
        if v > 0 and regions.id[i] > 0 and not _is_root_region(brain_atlas, int(regions.id[i]))
    }


def _region_name(brain_atlas: AllenAtlas, rid: int) -> str:
    """The Allen structure name of a region ID ("Hippocampal formation" for HPF)."""
    return str(brain_atlas.regions.get(rid).name[0])


def _region_color(brain_atlas: AllenAtlas, rid: int):
    """
    Return the color of a region ID: the paper's Cosmos colors, which _release sets on every
    BrainRegions, else the canonical Allen color.

    Used identically by every panel of this figure.
    """
    return tuple(brain_atlas.regions.get(rid).rgb[0] / 255.0)


def _count_regions(
    rids: np.ndarray,
    *,
    brain_atlas: AllenAtlas,
) -> dict[int, int]:
    """Count valid regions after removing Cosmos root robustly."""
    rids = np.asarray(rids, dtype=int)

    valid = rids > 0
    root_ids = _root_region_ids(brain_atlas)
    if root_ids:
        valid &= ~np.isin(
            rids,
            np.asarray(sorted(root_ids), dtype=int),
        )

    rids = rids[valid]

    ids, counts = np.unique(
        rids,
        return_counts=True,
    )
    return dict(
        zip(ids.tolist(), counts.tolist())
    )


def _plot_region_sampling_density(
    ax,
    counts: dict[int, int],
    *,
    region_volumes_mm3: dict[int, float],
    brain_atlas: AllenAtlas,
    title: str,
    ylabel: str,
    max_regions: Optional[int] = None,
):
    """
    Plot sampling density = number of observations / brain-region volume.
    """
    if len(counts) == 0:
        ax.text(
            0.5,
            0.5,
            "No valid regions",
            ha="center",
            va="center",
        )
        ax.set_axis_off()
        return

    rows = []
    for rid, count in counts.items():
        if _is_root_region(
            brain_atlas,
            int(rid),
        ):
            continue

        volume = region_volumes_mm3.get(
            int(rid),
            np.nan,
        )
        if (
            not np.isfinite(volume)
            or volume <= 0
        ):
            continue

        rows.append(
            (
                int(rid),
                float(count) / float(volume),
            )
        )

    if not rows:
        ax.text(
            0.5,
            0.5,
            "No regions with valid volumes",
            ha="center",
            va="center",
        )
        ax.set_axis_off()
        return

    rids = np.asarray(
        [row[0] for row in rows],
        dtype=int,
    )
    density = np.asarray(
        [row[1] for row in rows],
        dtype=float,
    )

    order = np.argsort(density)[::-1]
    if max_regions is not None:
        order = order[:max_regions]

    rids = rids[order]
    density = density[order]

    # Full structure names: the bars are where the reader first meets the regions.
    labels = [
        _region_name(
            brain_atlas,
            int(rid),
        )
        for rid in rids
    ]
    colors = [
        _region_color(
            brain_atlas,
            int(rid),
        )
        for rid in rids
    ]

    x = np.arange(len(rids))
    ax.bar(
        x,
        density,
        width=0.78,
        color=colors,
        edgecolor=[tuple(0.72 * np.asarray(c)) for c in colors],
        linewidth=0.4,
    )
    ax.set_xlim(-0.6, len(rids) - 0.4)

    ax.set_title(
        title,
        pad=4,
    )
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(
        labels,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
    )
    ax.tick_params(
        axis="x",
        labelsize=6,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _pick_random_probe_for_panel_c(
    *,
    pids: np.ndarray,
    ephys: np.ndarray,
    probe_positions: np.ndarray,
    feature_list: list[str],
    brain_atlas: AllenAtlas,
    mapping: str,
    mirror_fn,
    seed: int,
) -> int:
    """
    Pick a reproducible random probe with enough finite NON-ROOT observations
    for all nine requested panel-c features.
    """
    feature_indices = [
        feature_list.index(name)
        for group in PANEL_C_FEATURE_GROUPS.values()
        for name in group
    ]

    candidates = []

    for p_idx in range(len(pids)):
        xyz = np.asarray(
            probe_positions[p_idx],
            dtype=np.float32,
        )
        values = np.asarray(
            ephys[p_idx]
        )[:, feature_indices]

        valid_xyz = ~np.all(
            xyz == 0.0,
            axis=1,
        )

        xyz_eval = xyz.copy()
        if mirror_fn is not None:
            nonzero = np.flatnonzero(valid_xyz)
            xyz_eval[nonzero] = mirror_fn(
                xyz_eval[nonzero]
            )

        rids = np.full(
            len(xyz),
            -1,
            dtype=int,
        )
        if np.any(valid_xyz):
            rids[valid_xyz] = brain_atlas.get_labels(xyz_eval[valid_xyz], mapping=mapping, mode="clip")

        non_root = valid_xyz & ~np.isin(rids, list(_root_region_ids(brain_atlas)))

        finite_all = np.isfinite(
            values
        ).all(axis=1)

        n_good = int(
            np.sum(
                non_root
                & finite_all
            )
        )

        if n_good >= 20:
            candidates.append(p_idx)

    if not candidates:
        raise RuntimeError(
            "Could not find a probe with >=20 valid non-root channels "
            "for all panel-c features."
        )

    rng = np.random.default_rng(seed)
    return int(
        rng.choice(candidates)
    )


def _probe_labels(probe_xyz, brain_atlas: AllenAtlas, mapping: str, mirror_fn) -> np.ndarray:
    """Region id of each channel in ``mapping`` (-1 for channels without a position)."""
    xyz = np.asarray(probe_xyz, dtype=np.float32)
    valid = ~np.all(xyz == 0.0, axis=1)
    rids = np.full(len(xyz), -1, dtype=int)
    if np.any(valid):
        xyz_eval = xyz[valid].copy()
        if mirror_fn is not None:
            xyz_eval = mirror_fn(xyz_eval)
        rids[valid] = brain_atlas.get_labels(xyz_eval, mapping=mapping, mode="clip")
    return rids


def _pick_repeated_site_probe(
    *,
    pids: np.ndarray,
    ephys: np.ndarray,
    probe_positions: np.ndarray,
    feature_list: list[str],
    brain_atlas: AllenAtlas,
    mirror_fn,
) -> int:
    """
    The repeated-site insertion with the median LFP power in the dentate gyrus (no visual choice).

    Candidates: insertions of the release with the Alyx tag REPEATED_SITE_TAG (PUBLIC_RELEASES), at
    least MIN_DG_CHANNELS channels in DG (Beryl) and the panel-i features finite on at least 90% of
    their channels in the brain. Each is scored by the mean, over its DG channels, of the LFP RMS
    z-scored across the channels of the probe, as panel i shows it; the candidate with the median score
    is returned (the lower middle one for an even count). DG stands out on every candidate, so the
    median shows a typical repeated-site profile, not the most striking one.
    """
    import json

    repeated = set(json.loads(Path(PUBLIC_RELEASES).read_text())[REPEATED_SITE_TAG])
    features = [f for group in PANEL_C_FEATURE_GROUPS.values() for f in group]
    columns = [feature_list.index(f) for f in features]
    i_lfp = features.index("rms_lf")
    dg = brain_atlas.regions.acronym2id("DG")[0]
    scored = []
    for p_idx, pid in enumerate(np.asarray(pids).astype(str)):
        if pid not in repeated:
            continue
        beryl = _probe_labels(probe_positions[p_idx], brain_atlas, "Beryl", mirror_fn)
        valid = beryl != -1
        in_dg = beryl == dg
        values = np.asarray(ephys[p_idx], dtype=float)[:, columns]
        in_brain = valid & (beryl > 0)
        if in_dg.sum() < MIN_DG_CHANNELS or np.isfinite(values[in_brain]).all(axis=1).mean() < 0.9:
            continue
        v = values[valid]
        sd = np.nanstd(v, axis=0)
        z = (v - np.nanmean(v, axis=0)) / np.where(sd > 1e-12, sd, 1.0)
        scored.append((float(np.nanmean(z[in_dg[valid], i_lfp])), pid, p_idx))
    if not scored:
        raise RuntimeError("No repeated-site insertion qualifies for panel i.")
    scored.sort()
    score, pid, p_idx = scored[(len(scored) - 1) // 2]
    print(f"[dataset_summary] panel i repeated site: {pid} (median of {len(scored)} candidates; "
          f"z-scored LFP RMS in DG {score:+.2f}, range {scored[0][0]:+.2f} to {scored[-1][0]:+.2f})")
    return p_idx


def _region_path(probe_xyz, brain_atlas: AllenAtlas, mirror_fn, min_channels: int = 20) -> list[str]:
    """The Cosmos regions with at least ``min_channels`` channels, in channel order (root left out)."""
    rids = _probe_labels(probe_xyz, brain_atlas, "Cosmos", mirror_fn)
    path = []
    for rid in rids:
        if rid <= 0 or np.sum(rids == rid) < min_channels:
            continue
        acronym = brain_atlas.regions.id2acronym(rid)[0]
        if acronym != "root" and acronym not in path:
            path.append(acronym)
    return path


def _plot_probe_feature_panel(
    fig,
    ax,
    cax,
    *,
    pid: str,
    probe_ephys: np.ndarray,
    probe_xyz: np.ndarray,
    feature_list: list[str],
    brain_atlas: AllenAtlas,
    mapping: str,
    mirror_fn,
    title: str = "Z-scored feature profiles along one probe",
    ylabel: bool = True,
):
    """
    Panel i: z-scored electrophysiological feature heatmap for one probe, in ``ax``, with its
    color bar in ``cax`` (None: no color bar). The colors run from -Z_LIMIT to Z_LIMIT, so that the
    probes drawn side by side share one scale.

    Columns are electrophysiological features and rows are recording channels.
    Each feature is independently z-scored across valid recording channels.

    Visual conventions:
      - thin borders separate every feature column
      - thicker borders separate feature groups
      - rows are drawn at their distance along the probe (Neuropixels 1.0: two channels every
        20 um, so 10 um per channel row), every channel with a position, in or outside the brain;
        missing values stay grey
      - no y ticks: a scale bar gives the distance along the probe
      - group labels sit directly above the heatmap
      - the panel title is placed higher to avoid overlap with group labels
    """

    probe_xyz = np.asarray(
        probe_xyz,
        dtype=np.float32,
    )
    valid_xyz = ~np.all(
        probe_xyz == 0.0,
        axis=1,
    )

    xyz_eval = probe_xyz.copy()
    if mirror_fn is not None:
        nonzero = np.flatnonzero(valid_xyz)
        xyz_eval[nonzero] = mirror_fn(
            xyz_eval[nonzero]
        )

    rids = np.full(
        len(probe_xyz),
        -1,
        dtype=int,
    )
    if np.any(valid_xyz):
        rids[valid_xyz] = brain_atlas.get_labels(xyz_eval[valid_xyz], mapping=mapping, mode="clip")

    # Every channel with a position is drawn, including those in fiber tracts, ventricles and
    # outside the brain: the alignment and the localization use them too.
    keep = valid_xyz.copy()

    valid_indices = np.flatnonzero(keep)

    if len(valid_indices) == 0:
        raise RuntimeError(
            f"Selected probe {pid} has no valid non-root channels."
        )

    selected_features = [
        feat
        for features in PANEL_C_FEATURE_GROUPS.values()
        for feat in features
    ]
    feature_indices = [feature_list.index(feat) for feat in selected_features]

    values = np.asarray(
        probe_ephys[np.ix_(valid_indices, feature_indices)],
        dtype=float,
    )

    # Z-score each feature independently across channels.
    mean = np.nanmean(values, axis=0, keepdims=True)
    std = np.nanstd(values, axis=0, keepdims=True)
    std[~np.isfinite(std) | (std < 1e-12)] = 1.0
    z = (values - mean) / std

    # One symmetric color range for every probe of the panel; beyond it the color saturates.
    vmax = Z_LIMIT

    # Rows at their distance along the probe, from the first to the last kept channel.
    first, last = int(valid_indices.min()), int(valid_indices.max())
    z_rows = np.full((last - first + 1, z.shape[1]), np.nan)
    z_rows[valid_indices - first] = z
    top_um, bottom_um = first * CHANNEL_ROW_UM, (last + 1) * CHANNEL_ROW_UM
    cmap = plt.get_cmap(FEATURE_CMAP).copy()
    cmap.set_bad("0.85")
    im = ax.imshow(
        z_rows,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=-vmax,
        vmax=vmax,
        origin="upper",
        extent=[-0.5, z.shape[1] - 0.5, bottom_um, top_um],
    )

    # Left of the features: the Cosmos and Beryl regions of the same channel rows (atlas colors,
    # black outside the brain), each a stripe with the acronyms of its longer runs.
    # Vector rectangles, one per run of a region: images side by side are merged into one bitmap in
    # the PDF, which turns the gap between the stripes into a gray line.
    from matplotlib.patches import Rectangle

    # The x range first: the fit of each acronym in its stripe is measured in display units.
    x_left = REGION_STRIPE_X[0] - REGION_STRIPE_W / 2
    ax.set_xlim(x_left, z.shape[1] - 0.5)
    renderer = fig.canvas.get_renderer()
    pad_px = REGION_LABEL_PAD_PT * fig.dpi / 72
    stripe_px = abs(ax.transData.transform((REGION_STRIPE_W, 0))[0] - ax.transData.transform((0, 0))[0])
    region_x = {"Cosmos": REGION_STRIPE_X[0], "Beryl": REGION_STRIPE_X[1]}
    for name, x0 in region_x.items():
        id_rows = np.full(last - first + 1, -1, dtype=int)  # -1: no channel on this row
        id_rows[valid_indices - first] = brain_atlas.get_labels(xyz_eval[valid_indices], mapping=name, mode="clip")
        edges = np.flatnonzero(np.diff(id_rows)) + 1
        for start, stop in zip(np.r_[0, edges], np.r_[edges, len(id_rows)]):
            rid = int(id_rows[start])
            if rid == -1:
                color = "0.85"  # as missing values in the heatmap
            elif rid == 0:
                color = "black"  # outside the brain
            else:
                color = brain_atlas.regions.get(rid).rgb[0] / 255.0
            y0 = top_um + start * CHANNEL_ROW_UM
            height = (stop - start) * CHANNEL_ROW_UM
            ax.add_patch(Rectangle((x0 - REGION_STRIPE_W / 2, y0), REGION_STRIPE_W, height, facecolor=color,
                                   edgecolor="none", lw=0, zorder=2))
            if rid <= 0:
                continue
            acronym = brain_atlas.regions.id2acronym(rid)[0]
            if acronym == "root":
                continue
            # Horizontal, and only where it fits inside its run, so that labels never overlap or spill
            # out of their stripe.
            label = ax.text(x0, y0 + height / 2, acronym, ha="center", va="center",
                            fontsize=REGION_LABEL_PT, color="black", zorder=5)
            box = label.get_window_extent(renderer)
            run_px = abs(ax.transData.transform((0, y0 + height))[1] - ax.transData.transform((0, y0))[1])
            if box.width > stripe_px - 2 * pad_px or box.height > run_px - pad_px:
                label.remove()
    ax.text(np.mean(list(region_x.values())), 1.035, "Regions", transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=5, fontweight="bold", clip_on=False)

    display_labels = [
        DISPLAY_FEATURE_NAMES.get(feat, feat)
        for feat in selected_features
    ]
    # No ticks under the region stripes: the caption names their levels (Cosmos left, Beryl right).
    ax.set_xticks(list(np.arange(len(selected_features))))
    # Vertical: two probes share the row, and at 45 degrees the two-line names of neighboring columns
    # overlap.
    ax.set_xticklabels(
        display_labels,
        rotation=90,
        ha="right",
        va="center",
        rotation_mode="anchor",
        fontsize=5,
    )

    # No channel ticks: a vertical scale bar gives the distance along the probe.
    ax.set_yticks([])
    ax.tick_params(axis="y", left=False, labelleft=False)
    if ylabel:
        ax.set_ylabel("Channel depth along the probe", labelpad=24)  # clear of the scale bar and its label
    # The bar sits 0.13 in left of the heatmap and its label 0.07 in further, whatever the
    # width of the feature columns.
    column_in = ax.get_position().width * fig.get_figwidth() / (z.shape[1] - 0.5 - x_left)
    bar_x = x_left - 0.13 / column_in
    ax.plot([bar_x, bar_x], [bottom_um, bottom_um - SCALE_BAR_UM], color="black", lw=1.5,
            solid_capstyle="butt", clip_on=False)
    ax.text(bar_x - 0.07 / column_in, bottom_um - SCALE_BAR_UM / 2, f"{SCALE_BAR_UM / 1000:g} mm",
            rotation=90, ha="right", va="center", fontsize=6, clip_on=False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Electrophysiological feature")

    # Put the title clearly above the feature-group labels.
    ax.set_title(
        title,
        fontsize=7,
        y=TITLE_Y_ROW3,
        pad=0,
    )

    n_features = len(selected_features)

    # Thin border between EVERY feature column.
    for boundary in np.arange(0.5, n_features - 0.5, 1.0):
        ax.axvline(
            boundary,
            color="black",
            linewidth=0.25,
            alpha=0.8,
            zorder=3,
        )

    # Thicker borders between the three feature groups.
    group_lengths = [len(v) for v in PANEL_C_FEATURE_GROUPS.values()]
    group_boundaries = np.cumsum(group_lengths)[:-1] - 0.5
    for boundary in group_boundaries:
        ax.axvline(
            boundary,
            color="black",
            linewidth=0.8,
            alpha=1.0,
            zorder=4,
        )

    # Group labels between the heatmap and the title.
    left = 0
    for group_name, features in PANEL_C_FEATURE_GROUPS.items():
        right = left + len(features)
        center = (left + right - 1) / 2
        ax.text(
            center,
            1.035,
            group_name,
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="bottom",
            fontsize=5,
            fontweight="bold",
            linespacing=1.0,
            clip_on=False,
        )
        left = right

    if cax is not None:
        cbar = fig.colorbar(
            im,
            cax=cax,
            extend="both",
        )
        cbar.set_label("Z score", fontsize=7)
        cbar.ax.tick_params(labelsize=6)

    return [ax]


def _rolling_rms(
    signal: np.ndarray,
    window_samples: int,
) -> np.ndarray:
    """Centered rolling RMS with edge padding, used only for panel-d cartoons."""
    signal = np.asarray(signal, dtype=float)
    window_samples = max(int(window_samples), 1)

    kernel = np.ones(
        window_samples,
        dtype=float,
    ) / float(window_samples)

    squared_mean = np.convolve(
        signal ** 2,
        kernel,
        mode="same",
    )
    return np.sqrt(
        np.maximum(squared_mean, 0.0)
    )


def _simple_psd(signal: np.ndarray, fs_hz: float):
    """Small dependency-free one-sided periodogram for the explanatory cartoon."""
    signal = np.asarray(
        signal,
        dtype=float,
    )
    signal = signal - np.mean(signal)

    window = np.hanning(len(signal))
    xw = signal * window

    spectrum = np.fft.rfft(xw)
    freq = np.fft.rfftfreq(
        len(signal),
        d=1.0 / float(fs_hz),
    )
    psd = (
        np.abs(spectrum) ** 2
        / max(np.sum(window ** 2), 1e-12)
    )
    return freq, psd


def _draw_panel_d_lfp_rms(ax):
    """Panel e: representative LFP and time-resolved RMS computation, in microvolts.

    Schematic on a typical scale (LFP_SCALE_UV): the slow components reach about 150 uV."""
    fs = 2500.0
    duration = 0.60
    t = np.arange(
        int(fs * duration)
    ) / fs

    rng = np.random.default_rng(4)

    # Slow LFP-like signal with several oscillatory components and weak noise.
    signal = LFP_SCALE_UV * (
        0.72 * np.sin(
            2 * np.pi * 2.7 * t
        )
        + 0.34 * np.sin(
            2 * np.pi * 9.5 * t + 0.4
        )
        + 0.12 * np.sin(
            2 * np.pi * 48.0 * t + 0.8
        )
        + 0.06 * rng.standard_normal(
            len(t)
        )
    )

    # RMS is typically computed over a time window rather than once over the
    # entire recording. A 50-ms window gives an intuitive time-resolved cartoon.
    rms_trace = _rolling_rms(
        signal,
        window_samples=round(
            0.050 * fs
        ),
    )

    time_ms = t * 1000

    ax.plot(
        time_ms,
        signal,
        color="black",
        lw=0.75,
        label="Local field potential",
    )
    ax.plot(
        time_ms,
        rms_trace,
        color="tab:orange",
        lw=1.15,
        label="Root mean square (50 ms)",
    )
    ax.axhline(
        0,
        color="0.55",
        lw=0.4,
    )

    ax.set_title(
        "Local field potential signal",
        pad=2,
    )
    ax.set_ylabel("Voltage [µV]")
    ax.set_xlabel("Time [ms]")
    ax.set_xticks([])

    # Add vertical headroom so the legend does not occlude the traces.
    y_min = min(
        float(np.min(signal)),
        float(np.min(rms_trace)),
    )
    y_max = max(
        float(np.max(signal)),
        float(np.max(rms_trace)),
    )
    y_range = y_max - y_min

    ax.set_ylim(
        y_min - 0.08 * y_range,
        y_max + 0.45 * y_range,
    )

    ax.legend(
        frameon=False,
        fontsize=5.7,
        loc="upper right",
        handlelength=1.5,
    )
    ax.spines[["top", "right"]].set_visible(False)


def _draw_panel_d_lfp_psd(ax):
    """
    Bottom-left: realistic schematic LFP spectrum.

    The spectrum has a broadband 1/f-like decay plus an alpha bump and a much
    smaller broad gamma elevation. The shaded regions indicate the bands whose
    integrated PSD values enter the feature table.
    """
    rng = np.random.default_rng(5)

    freq = np.linspace(
        0.5,
        100.0,
        600,
    )

    # Aperiodic background: approximately 1/f^1.35.
    background = 1.0 / (
        freq + 1.5
    ) ** 1.35

    # Oscillatory structure on top of the aperiodic background.
    alpha_bump = 0.055 * np.exp(
        -0.5
        * ((freq - 10.0) / 2.2) ** 2
    )
    gamma_bump = 0.0065 * np.exp(
        -0.5
        * ((freq - 52.0) / 15.0) ** 2
    )

    # Small correlated-looking multiplicative roughness makes the schematic
    # resemble a measured periodogram without overwhelming the main structure.
    rough = rng.normal(
        0.0,
        0.055,
        size=len(freq),
    )
    rough = np.convolve(
        rough,
        np.ones(9) / 9,
        mode="same",
    )

    psd = (
        background
        + alpha_bump
        + gamma_bump
    ) * np.exp(rough)

    ax.axvspan(
        8,
        12,
        color="tab:blue",
        alpha=0.18,
        lw=0,
        label="Alpha band",
    )
    ax.axvspan(
        30,
        90,
        color="tab:orange",
        alpha=0.14,
        lw=0,
        label="Gamma band",
    )

    ax.plot(
        freq,
        psd,
        color="black",
        lw=0.85,
        label="Power spectral density",
    )

    # Above the axes: the alpha band sits against the y axis, where a label inside the plot
    # overlapped the tick labels.
    ax.text(
        8,
        1.02,
        "Alpha-band PSD",
        transform=ax.get_xaxis_transform(),
        fontsize=6.3,
        ha="left",
        va="bottom",
        clip_on=False,
    )
    ax.text(
        58,
        np.interp(58, freq, psd) * 1.55,
        "Gamma-band PSD",
        fontsize=6.3,
        ha="center",
        va="bottom",
    )

    ax.set_xlim(
        0,
        100,
    )
    ax.set_yscale("log")
    ax.set_xlabel("Frequency [Hz]")
    ax.set_ylabel("PSD [a.u.]")
    ax.legend(
        frameon=False,
        fontsize=5.3,
        loc="upper right",
        handlelength=1.4,
    )
    ax.spines[["top", "right"]].set_visible(False)


def _draw_panel_d_alpha(ax):
    """
    Bottom-middle: alpha_mean / alpha_std.

    The plotted quantity is the per-spike localization amplitude. The mean and
    standard deviation summarize this empirical spike-wise distribution.
    """
    rng = np.random.default_rng(19)

    alpha = rng.normal(
        loc=1.0,
        scale=0.20,
        size=450,
    )
    alpha = alpha[
        alpha > 0
    ]

    mean = float(
        np.mean(alpha)
    )
    std = float(
        np.std(alpha)
    )

    bins = np.linspace(
        max(
            0,
            alpha.min() - 0.05,
        ),
        alpha.max() + 0.05,
        28,
    )

    counts, edges = np.histogram(
        alpha,
        bins=bins,
        density=True,
    )
    centers = 0.5 * (
        edges[:-1]
        + edges[1:]
    )

    ax.plot(
        centers,
        counts,
        color="black",
        lw=0.9,
    )

    ymax = float(
        np.max(counts)
    )

    # The mean line stops below its label, which sits above the distribution.
    line_top = ymax * 1.10
    ax.plot(
        [mean, mean],
        [0, line_top],
        color="black",
        lw=0.9,
        ls="--",
    )
    ax.text(
        mean,
        line_top + ymax * 0.03,
        "Mean localization amplitude",
        fontsize=6.2,
        ha="center",
        va="bottom",
    )

    # One standard deviation either side of the mean, at the height where a normal density
    # falls to exp(-1/2) of its peak, so the arrow tips meet the flanks of the distribution.
    # Its label is on the right side, level with the arrow.
    arrow_y = ymax * np.exp(-0.5)
    ax.annotate(
        "",
        xy=(mean - std, arrow_y),
        xytext=(mean + std, arrow_y),
        arrowprops=dict(
            arrowstyle="<->",
            lw=0.9,
            color="black",
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=6,
    )
    ax.text(
        mean + std + 0.06,
        arrow_y,
        "Localization\namplitude SD",
        fontsize=6.2,
        ha="left",
        va="center",
    )

    ax.set_xlim(
        bins[0],
        bins[-1] + 0.25,
    )
    ax.set_ylim(
        0,
        ymax * 1.30,
    )
    # The localization amplitude alpha is fitted on recordings divided by each channel's RMS (ibleatools
    # features.py), and the point-source model predicts amplitude alpha / distance (um): RMS x um, not volts.
    ax.set_xlabel("Localization amplitude α (RMS × µm)")
    ax.set_ylabel("Density")
    ax.spines[["top", "right"]].set_visible(False)


def _draw_panel_g_spike_count(ax):
    """
    Panel g: spike_count. A synthetic AP-band trace, with the spikes detected on the channel: those
    whose trough crosses the detection threshold (4 x RMS, as DARTsort is run in ibleatools
    features.py). Their number per second of recording is the feature (log2 in the feature table).
    Built in units of the channel's RMS and drawn in microvolts for a typical AP-band RMS
    (AP_RMS_UV). Schematic, not recorded data.
    """
    rng = np.random.default_rng(7)
    fs, dur_s, thr = 30_000, 0.1, 4.0
    n = int(fs * dur_s)
    t_ms = np.arange(n) / fs * 1e3
    noise = np.convolve(rng.normal(size=n + 20), np.ones(9) / 3.0, mode="same")[:n]
    trace = noise / noise.std()
    tk = np.arange(-30, 31) / fs * 1e3  # +-1 ms
    shape = -np.exp(-0.5 * (tk / 0.12) ** 2) + 0.35 * np.exp(-0.5 * ((tk - 0.35) / 0.2) ** 2)
    detected = [8, 36, 56, 74, 92]  # ms; no spike from 9 to 35 ms, where the threshold label sits
    small = [46, 83]  # below the threshold: not counted
    for t0, amp in [(d, rng.uniform(7.0, 9.5)) for d in detected] + [(s, rng.uniform(2.2, 2.8)) for s in small]:
        i0 = int(t0 * fs / 1e3)
        trace[i0 - 30:i0 + 31] += amp * shape
    uv = AP_RMS_UV  # every vertical position below is in RMS units, drawn in microvolts
    ax.plot(t_ms, trace * uv, color="0.2", lw=0.3)
    ax.axhline(-thr * uv, color="0.45", lw=0.7, ls=(0, (3, 2)))
    ax.text(22.0, (-thr - 0.5) * uv, "threshold\n4 × RMS", fontsize=5.0, ha="center", va="top", color="0.35",
            linespacing=1.0)
    ymax = trace.max() + 1.5
    ax.scatter(detected, np.full(len(detected), ymax * uv), marker="|", s=28, lw=0.9, color="black", zorder=5)
    # Centered over the trace, clear of the y axis.
    ax.text(t_ms[-1] / 2, (ymax + 1.4) * uv, f"{len(detected)} detected spikes in {1000 * dur_s:.0f} ms\n"
            f"= {len(detected) / dur_s:.0f} spikes/s", fontsize=5.0, ha="center", va="bottom",
            multialignment="center", linespacing=1.1)
    ax.set_xlim(0, t_ms[-1])
    ax.set_ylim((trace.min() - 1.0) * uv, (ymax + 7.0) * uv)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("AP band [µV]")
    ax.spines[["top", "right"]].set_visible(False)


def _draw_panel_d_waveform(ax):
    """Right: waveform with its spike width and peak-to-trough ratio.

    The peak-to-trough stretch runs from the spike's main (negative) peak to the largest rebound
    after it, as in ibldsp: its width is the spike width and its height sets the peak-to-trough
    ratio, each shown by a two-sided arrow.
    """
    t = np.linspace(-0.75, 1.25, 260)

    waveform = (
        0.18 * np.exp(
            -0.5 * ((t + 0.28) / 0.13) ** 2
        )
        - 1.00 * np.exp(
            -0.5 * ((t - 0.02) / 0.10) ** 2
        )
        + 0.52 * np.exp(
            -0.5 * ((t - 0.42) / 0.17) ** 2
        )
    )

    ax.plot(
        t,
        waveform,
        color="black",
        lw=1.1,
        zorder=2,
    )
    ax.axhline(
        0,
        color="black",
        lw=0.45,
        zorder=1,
    )

    peak_idx = int(np.argmin(waveform))
    trough_idx = peak_idx + int(np.argmax(waveform[peak_idx:]))
    peak_t, peak_v = float(t[peak_idx]), float(waveform[peak_idx])
    trough_t, trough_v = float(t[trough_idx]), float(waveform[trough_idx])

    ax.scatter(
        [peak_t, trough_t],
        [peak_v, trough_v],
        s=14,
        color="black",
        zorder=5,
    )

    guide = dict(color="0.55", lw=0.7, ls=":", zorder=1)
    two_sided = dict(arrowstyle="<->", lw=1.0, color="black", shrinkA=0, shrinkB=0)

    # Spike width: the time from the peak to the trough, below the waveform.
    width_y = peak_v - 0.10
    ax.plot([peak_t, peak_t], [peak_v, width_y], **guide)
    ax.plot([trough_t, trough_t], [trough_v, width_y], **guide)
    ax.annotate("", xy=(peak_t, width_y), xytext=(trough_t, width_y), arrowprops=two_sided, zorder=6)
    ax.text(
        0.5 * (peak_t + trough_t),
        width_y - 0.05,
        "Spike width",
        fontsize=6,
        ha="center",
        va="top",
    )

    # Peak-to-trough ratio: the height between the peak and the trough, right of the waveform.
    height_x = trough_t + 0.30
    ax.plot([peak_t, height_x], [peak_v, peak_v], **guide)
    ax.plot([trough_t, height_x], [trough_v, trough_v], **guide)
    ax.annotate("", xy=(height_x, peak_v), xytext=(height_x, trough_v), arrowprops=two_sided, zorder=6)
    ax.text(
        height_x + 0.05,
        0.5 * (peak_v + trough_v),
        "Peak-to-trough\nratio",
        fontsize=6,
        linespacing=1.0,
        ha="left",
        va="center",
    )

    ax.set_xlim(-0.65, 1.6)  # room on the right for the peak-to-trough label
    ax.set_ylim(
        width_y - 0.22,
        max(waveform) + 0.22,
    )
    ax.set_title(
        "Average spike waveform",
        pad=2,
    )
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Normalized amplitude")
    ax.spines[["top", "right"]].set_visible(False)


# -----------------------------------------------------------------------------
# Layout
# -----------------------------------------------------------------------------
#
#   row 1   a  3D render of the neurons      b  sagittal / coronal / horizontal projections
#   row 2   c  channel sampling density      e  LFP signal              f  LFP power spectrum
#           d  neuron sampling density       g  spike magnitudes        h  average spike waveform
#   row 3   i  feature profiles along one probe, the last panel
#
# Every box is (x, y, width, height) in inches from the top left of the page.

PAGE_IN = (6.373, 8.48)
RENDER_BOX = (0.14, 0.12, 3.10)  # x, y, width; the height follows the image
PROJECTIONS_BOX = (3.40, 0.10, 2.85)  # x, y, width
CHANNEL_BARS_BOX = (0.46, 2.64, 1.80, 0.72)
NEURON_BARS_BOX = (0.46, 4.28, 1.80, 0.72)
# Panels e-h, at the size of the axes of the earlier layout's panel c
SIGNAL_BOXES = {
    "lfp_rms": (2.911, 2.609, 1.454, 1.118),
    "lfp_psd": (4.872, 2.609, 1.454, 1.118),
    "alpha": (2.911, 4.198, 1.454, 1.118),
    "waveform": (4.872, 4.198, 1.454, 1.118),
}
# Panel i: two probes side by side, each with its region stripes and eight feature columns, and one
# color bar for both; the second leaves room on its left for its own scale bar.
HEATMAP_BOXES = ((0.50, 6.28, 2.50, 1.22), (3.40, 6.28, 2.50, 1.22))
COLORBAR_BOX = (3.40 + 2.50 + 0.07, 6.28, 0.065, 1.22)

# Panel b's legend, in the order of the Cosmos hierarchy
COSMOS_LEGEND = ["Isocortex", "OLF", "HPF", "CTXsp", "CNU", "TH", "HY", "MB", "HB", "CB"]


def _ax_at(fig, box):
    """Axes at ``box`` = (x, y, width, height) inches from the top left of the page."""
    W, H = PAGE_IN
    x, y, w, h = box
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def _plot_neuron_render(fig, *, xyz_um, colors, surface, n_neurons, n_insertions):
    """Panel a: every neuron as a sphere in a 3D render of the brain, with the counts."""
    img = _neuron_map.render_neurons_3d(xyz_um, colors, surface)
    x, y, w = RENDER_BOX
    ax = _ax_at(fig, (x, y, w, w * img.shape[0] / img.shape[1]))
    ax.imshow(img, interpolation="none")
    ax.axis("off")
    ax.text(0.0, 1.0, f"{n_neurons:,} neurons\n{n_insertions:,} insertions", transform=ax.transAxes,
            va="top", fontsize=7, linespacing=1.35)
    return ax


# -----------------------------------------------------------------------------
# Figure
# -----------------------------------------------------------------------------

def plot_ephys_atlas_dataset_summary_figure_ibl_style(
    *,
    brain_atlas: AllenAtlas,
    feature_list: list[str],
    pids: np.ndarray,
    ephys: np.ndarray,
    probe_positions: np.ndarray,
    unit_cosmos_path: Path,
    unit_pids_path: Path,
    unit_xyz_path: Path,
    surface_cache_path: Optional[Path] = None,
    save_path: Optional[Path] = None,
    seed: int = 0,
    mapping: str = "Cosmos",
    mirror_fn=mirror_xyz_to_left,
    max_regions: Optional[int] = None,
    dpi: int = 600,
):
    """
    The dataset summary figure:
      a. 3D render of every neuron in the brain.
      b. The neurons in sagittal, coronal and horizontal projections.
      c. Recording-channel sampling density by brain region.
      d. Sorted-neuron sampling density by brain region.
      e-h. Cartoons explaining representative features: the LFP signal and its spectrum,
           the spike magnitudes and the average spike waveform.
      i. Z-scored channel-by-feature heatmaps of two probes: the repeated-site insertion with the
         median LFP power in the dentate gyrus, and a seeded random probe elsewhere.

    Cosmos root (rid=1) is excluded throughout.
    """
    figure_style()

    region_volumes_mm3 = _cosmos_region_volumes_mm3(
        brain_atlas,
        mapping=mapping,
    )

    # ------------------------------------------------------------------
    # Panel c: channel sampling density by region
    # ------------------------------------------------------------------
    channel_rids = []
    for xyz in probe_positions:
        xyz = np.asarray(xyz, dtype=np.float32)
        valid = ~np.all(xyz == 0.0, axis=1)
        xyz_valid = xyz[valid]

        if mirror_fn is not None:
            xyz_valid = mirror_fn(xyz_valid)

        if len(xyz_valid):
            channel_rids.append(
                brain_atlas.get_labels(xyz_valid, mapping=mapping, mode="clip")
            )

    channel_rids = (
        np.concatenate(channel_rids)
        if channel_rids
        else np.zeros(0, dtype=int)
    )
    channel_counts = _count_regions(
        channel_rids,
        brain_atlas=brain_atlas,
    )

    # ------------------------------------------------------------------
    # Panels a, b and d: the neurons, their positions and their density by region
    # ------------------------------------------------------------------
    unit_rids = np.load(unit_cosmos_path, allow_pickle=True).astype(int)
    unit_pids = np.load(unit_pids_path, allow_pickle=True).astype(str)
    unit_xyz = np.load(unit_xyz_path, allow_pickle=False)
    if not len(unit_rids) == len(unit_pids) == len(unit_xyz):
        raise ValueError(
            f"unit Cosmos IDs ({len(unit_rids)}), unit PIDs ({len(unit_pids)}) and unit "
            f"positions ({len(unit_xyz)}) have different lengths."
        )
    unit_counts = _count_regions(
        unit_rids,
        brain_atlas=brain_atlas,
    )
    # Mirrored about the annotation's plane of symmetry, not bregma: see _neuron_map.
    unit_xyz_um = _neuron_map.neuron_positions_um(unit_xyz, brain_atlas)
    color_of = {rid: _region_color(brain_atlas, rid) for rid in np.unique(unit_rids)}
    unit_colors = [color_of[rid] for rid in unit_rids]
    surface = _neuron_map.brain_surface(brain_atlas, cache_path=surface_cache_path)

    # ------------------------------------------------------------------
    # Panel i: the repeated-site probe, chosen by rule, and the seeded random probe shown before
    # ------------------------------------------------------------------
    repeated_probe_idx = _pick_repeated_site_probe(
        pids=pids,
        ephys=ephys,
        probe_positions=probe_positions,
        feature_list=feature_list,
        brain_atlas=brain_atlas,
        mirror_fn=mirror_fn,
    )
    random_probe_idx = _pick_random_probe_for_panel_c(
        pids=pids,
        ephys=ephys,
        probe_positions=probe_positions,
        feature_list=feature_list,
        brain_atlas=brain_atlas,
        mapping=mapping,
        mirror_fn=mirror_fn,
        seed=seed,
    )

    panel_i_probes = [
        (repeated_probe_idx, "IBL repeated site: "),
        (random_probe_idx, ""),
    ]

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=PAGE_IN)

    # Row 1: where the neurons were recorded.
    ax_render = _plot_neuron_render(
        fig,
        xyz_um=unit_xyz_um,
        colors=unit_colors,
        surface=surface,
        n_neurons=len(unit_rids),
        n_insertions=len(np.unique(unit_pids)),
    )
    legend = [(acr, _region_color(brain_atlas, brain_atlas.regions.acronym2id(acr)[0])) for acr in COSMOS_LEGEND]
    projection_axes = _neuron_map.draw_projections(
        fig,
        PROJECTIONS_BOX,
        xyz_um=unit_xyz_um,
        colors=unit_colors,
        brain_atlas=brain_atlas,
        legend=legend,
        page_in=PAGE_IN,
    )

    # Row 2, left: sampling density by region.
    ax_ch = _ax_at(fig, CHANNEL_BARS_BOX)
    ax_unit = _ax_at(fig, NEURON_BARS_BOX)

    _plot_region_sampling_density(
        ax_ch,
        channel_counts,
        region_volumes_mm3=region_volumes_mm3,
        brain_atlas=brain_atlas,
        title="Channel sampling density by brain region",
        ylabel=r"Channels / mm$^3$",
        max_regions=max_regions,
    )

    _plot_region_sampling_density(
        ax_unit,
        unit_counts,
        region_volumes_mm3=region_volumes_mm3,
        brain_atlas=brain_atlas,
        title="Neuron sampling density by brain region",
        ylabel=r"Neurons / mm$^3$",
        max_regions=max_regions,
    )

    # Row 2, right: how the representative features are computed.
    signal_axes = {name: _ax_at(fig, box) for name, box in SIGNAL_BOXES.items()}
    _draw_panel_d_lfp_rms(signal_axes["lfp_rms"])
    _draw_panel_d_lfp_psd(signal_axes["lfp_psd"])
    _draw_panel_g_spike_count(signal_axes["alpha"])  # panel g: the spike count (was the localization amplitude)
    _draw_panel_d_waveform(signal_axes["waveform"])

    # Row 3: those features along two probes, side by side on one color scale.
    cax = _ax_at(fig, COLORBAR_BOX)
    panel_i_axes = []
    for k, ((p_idx, prefix), box) in enumerate(zip(panel_i_probes, HEATMAP_BOXES)):
        regions = _region_path(probe_positions[p_idx], brain_atlas, mirror_fn)
        path = " → ".join(regions)
        panel_i_axes += _plot_probe_feature_panel(
            fig,
            _ax_at(fig, box),
            cax if k == len(panel_i_probes) - 1 else None,
            pid=str(pids[p_idx]),
            probe_ephys=ephys[p_idx],
            probe_xyz=probe_positions[p_idx],
            feature_list=feature_list,
            brain_atlas=brain_atlas,
            mapping=mapping,
            mirror_fn=mirror_fn,
            title=prefix + path,
            ylabel=k == 0,
        )
        print(f"[dataset_summary] panel i probe {k + 1}: {pids[p_idx]} ({', '.join(regions)})")

    panel_label(ax_render, "a")
    panel_label(list(projection_axes.values()), "b")
    panel_label(ax_ch, "c")
    panel_label(ax_unit, "d")
    panel_label(signal_axes["lfp_rms"], "e")
    panel_label(signal_axes["lfp_psd"], "f")
    panel_label(signal_axes["alpha"], "g")
    panel_label(signal_axes["waveform"], "h")
    panel_label(panel_i_axes[0], "i")

    fig.align_ylabels([ax_ch, ax_unit])
    place_panel_labels(fig, rows=["ab", "cef", "d", "gh", "i"])

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")

    return fig


# -----------------------------------------------------------------------------
# Run config
# -----------------------------------------------------------------------------

@dataclass
class RunConfig:
    # Data used for panels a-c (downloaded under data_dir, outside the repository).
    data_dir: Path = DATA_DIR
    project: str = "ea_active"
    agg: str = "agg_full"
    vintage: str = VINTAGE

    # Released channel-level model on the Hugging Face Hub (or a local release directory).
    hf_repo_id: Optional[str] = CHANNEL_MODEL_REPO_ID

    hf_token: Optional[str] = None

    # Unit-level metadata used for panels a, b and d.
    #
    # This figure downloads/reads the same cell aggregates used by the
    # unit-level encoder preparation code and builds its own cosmos.npy/pids.npy/xyz.npy
    # cache. Large waveform/ACG files are not needed for this figure.
    unit_data_root: Path = DATA_DIR
    unit_project: str = UNIT_PROJECT_DEFAULT
    # Per release: the cached unit arrays depend on which insertions the QC filter leaves out.
    unit_cache_dir: Path = FIGURES_DIR / f"dataset_summary_unit_metadata_{CHANNEL_MODEL_TAG}"
    download_unit_data: bool = True
    overwrite_unit_cache: bool = False
    one_base_url: str = "https://alyx.internationalbrainlab.org"

    # The brain surface of panel a depends only on the atlas, so one cache serves every release.
    surface_cache_path: Path = FIGURES_DIR / f"dataset_summary_brain_surface_v{_neuron_map.SURFACE_VERSION}.vtp"

    output_path: Path = FIGURES_DIR / "dataset_summary.pdf"

    device: torch.device = get_device()
    seed: int = 0
    max_regions: Optional[int] = None


def main():
    cfg = RunConfig()

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    print(f"Using device: {cfg.device}")

    # ------------------------------------------------------------------
    # Load the released interpolation model from the Hugging Face Hub.
    # This also validates the saved feature ordering against FEATURE_LIST.
    # ------------------------------------------------------------------
    base_model, release_dir, release_features, release_config = (
        load_channel_interpolation_model_from_registry(
            vintage=cfg.vintage,
            device=cfg.device,
            hf_repo_id=cfg.hf_repo_id,
            hf_token=cfg.hf_token,
        )
    )

    # Keep this variable alive intentionally: this figure does not currently
    # perform interpolation, but loading the released model makes the figure
    # explicitly tied to the same versioned model/data release.
    _ = base_model

    data_cfg = release_config.get("data", {})
    saved_project = str(data_cfg.get("project", cfg.project))
    saved_agg = str(data_cfg.get("agg", cfg.agg))
    saved_vintage = str(data_cfg.get("vintage", cfg.vintage))

    if saved_vintage != cfg.vintage:
        raise RuntimeError(
            f"Requested vintage={cfg.vintage}, but release config says {saved_vintage}."
        )

    # Use the release's data identifiers so the figure cannot accidentally
    # combine a model release with a different data project/aggregation.
    pids, ephys, probe_positions, _ = LoadInsertionData(
        project=saved_project,
        agg=saved_agg,
        VINTAGE=saved_vintage,
        path_data=cfg.data_dir,
        exclude_pids=release_excluded_pids(),
    )

    pids = np.asarray(pids).astype(str)

    # ------------------------------------------------------------------
    # Download/prepare the unit-level metadata needed by panels a, b and d.
    # This mirrors the good-unit / misaligned-PID / Cosmos-remapping logic
    # used by the unit encoder preparation script.
    # ------------------------------------------------------------------
    unit_cosmos_path, unit_pids_path, unit_xyz_path = prepare_unit_metadata(
        root_path=cfg.unit_data_root,
        cache_dir=cfg.unit_cache_dir,
        project=cfg.unit_project,
        download=cfg.download_unit_data,
        one_base_url=cfg.one_base_url,
        overwrite_cache=cfg.overwrite_unit_cache,
    )

    plot_ephys_atlas_dataset_summary_figure_ibl_style(
        brain_atlas=AllenAtlas(),
        feature_list=release_features,
        pids=pids,
        ephys=ephys,
        probe_positions=probe_positions,
        unit_cosmos_path=unit_cosmos_path,
        unit_pids_path=unit_pids_path,
        unit_xyz_path=unit_xyz_path,
        surface_cache_path=cfg.surface_cache_path,
        save_path=cfg.output_path,
        seed=cfg.seed,
        mirror_fn=mirror_xyz_to_left,
        max_regions=cfg.max_regions,
    )

    print(f"[dataset_summary] saved {cfg.output_path}")


if __name__ == "__main__":
    main()
