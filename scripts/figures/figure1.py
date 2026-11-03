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

    print(f"[figure 1] loaded channel model vintage={vintage}")
    print(f"[figure 1] release directory: {release_dir}")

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


def prepare_figure1_unit_metadata(
    *,
    root_path: Path,
    cache_dir: Path,
    project: str = UNIT_PROJECT_DEFAULT,
    download: bool = True,
    one_base_url: str = "https://alyx.internationalbrainlab.org",
    overwrite_cache: bool = False,
) -> tuple[Path, Path, Path]:
    """
    Download the cell aggregate metadata needed by the Figure 1 neuron panels and create
    local ``cosmos.npy``, ``pids.npy`` and ``xyz.npy`` arrays using the same filtering logic
    as the unit-level encoder preparation code.

    Only the small cell metadata are needed here. We intentionally do NOT
    download the large multichannel waveform files or the 3D ACG aggregate,
    because Figure 1 only needs one Cosmos region ID, one PID and one position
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
                "Existing Figure 1 unit cache is inconsistent: "
                f"cosmos.npy has {len(cosmos)} rows, pids.npy {len(pids)} and xyz.npy {len(xyz)}. "
                "Delete the cache or set overwrite_unit_cache=True."
            )
        print(
            f"[figure 1] using cached unit metadata: {cache_dir} "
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
            "[figure 1] unit metadata not found locally; downloading "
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
            "Could not find the unit metadata required for the Figure 1 neuron panels:\n"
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
            "Expected df_clusters['bitwise_fail'] so Figure 1 uses the same "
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
    print(f"[figure 1] removed {n_removed:,} good units of insertions the release left out")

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
        f"[figure 1] prepared unit metadata: {len(cosmos_ids):,} units, "
        f"{len(np.unique(pids)):,} PIDs, "
        f"{len(np.unique(cosmos_ids))} Cosmos regions"
    )
    print(f"[figure 1] saved {cosmos_path}")
    print(f"[figure 1] saved {pids_path}")
    print(f"[figure 1] saved {xyz_path}")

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
    "alpha_mean": "Mean spike\nmagnitude",
    "alpha_std": "Spike magnitude\nSD",
    "spike_width_secs": "Spike width",
    "peak_to_trough_ratio_log": "Peak-to-trough\nratio (log)",
}


# Cosmos "root" is intentionally excluded from every Figure 1 panel.
EXCLUDED_REGION_IDS = {1}

# Panel d: distance along the probe of one channel row (Neuropixels 1.0: two channels every
# 20 um), and the length of its scale bar.
CHANNEL_ROW_UM = 10.0
SCALE_BAR_UM = 1000.0

# Row 3 (panels i and j): title height in axes fraction, above the two-line group labels of i.
TITLE_Y_ROW3 = 1.21


def _root_region_ids(
    brain_atlas: AllenAtlas,
) -> set[int]:
    """Return every atlas ID whose acronym is exactly 'root'."""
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
    root_ids.update(EXCLUDED_REGION_IDS)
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
    Compute the physical volume of each Cosmos region from the Allen atlas.

    Region volume is the number of atlas voxels assigned to a Cosmos region
    multiplied by the physical Allen-atlas voxel volume. The returned volumes
    are bilateral because Cosmos region IDs are shared across hemispheres.
    """
    labels = np.asarray(brain_atlas.label)

    # `label` stores Allen region indices. The requested atlas mapping converts
    # those to indices in brain_atlas.regions.
    mapping_indices = np.asarray(
        brain_atlas._get_mapping(mapping=mapping),
        dtype=np.int64,
    )
    mapped_region_indices = mapping_indices[
        labels.astype(np.int64)
    ]

    region_ids = np.asarray(
        brain_atlas.regions.id,
        dtype=np.int64,
    )
    mapped_region_ids = region_ids[
        mapped_region_indices
    ]

    # BrainCoordinates.dxyz is expressed in metres.
    if hasattr(brain_atlas.bc, "dxyz"):
        dxyz_m = np.asarray(
            brain_atlas.bc.dxyz,
            dtype=float,
        )
        voxel_volume_mm3 = float(
            np.prod(np.abs(dxyz_m)) * 1e9
        )
    else:
        # Conservative fallback for standard AllenAtlas instances.
        res_um = float(
            getattr(brain_atlas, "res_um", 25.0)
        )
        voxel_volume_mm3 = (
            res_um * 1e-3
        ) ** 3

    ids, counts = np.unique(
        mapped_region_ids,
        return_counts=True,
    )

    return {
        int(rid): float(count) * voxel_volume_mm3
        for rid, count in zip(ids, counts)
        if int(rid) > 0
        and not _is_root_region(
            brain_atlas,
            int(rid),
        )
    }


def _atlas_region_index(brain_atlas: AllenAtlas, rid: int) -> Optional[int]:
    """
    Convert an Allen/Cosmos region ID to an index in brain_atlas.regions.

    Region IDs are NOT array indices. The previous figure code indexed
    regions.rgb directly by rid, which can produce incorrect colors.
    """
    ids = np.asarray(brain_atlas.regions.id)
    hits = np.flatnonzero(ids == int(rid))
    if len(hits) == 0:
        return None
    return int(hits[0])


def _region_label(brain_atlas: AllenAtlas, rid: int) -> str:
    idx = _atlas_region_index(brain_atlas, rid)
    if idx is None:
        return str(int(rid))
    return str(brain_atlas.regions.acronym[idx])


def _region_name(brain_atlas: AllenAtlas, rid: int) -> str:
    """The Allen structure name of a region ID ("Hippocampal formation" for HPF)."""
    idx = _atlas_region_index(brain_atlas, rid)
    if idx is None:
        return str(int(rid))
    return str(brain_atlas.regions.name[idx])


def _region_color(brain_atlas: AllenAtlas, rid: int):
    """
    Return the color of a region ID: the paper's Cosmos colors, which _release sets on every
    BrainRegions, else the canonical Allen color.

    Used identically by every Figure 1 panel.
    """
    idx = _atlas_region_index(brain_atlas, rid)
    if idx is None:
        return (0.5, 0.5, 0.5)

    rgb = np.asarray(brain_atlas.regions.rgb[idx], dtype=float)
    if np.nanmax(rgb) > 1:
        rgb = rgb / 255.0
    return tuple(rgb[:3])


def _xyz_to_region_ids(
    brain_atlas: AllenAtlas,
    xyz_m: np.ndarray,
    *,
    mapping: str = "Cosmos",
    mode: str = "clip",
) -> np.ndarray:
    """
    Return actual region IDs at xyz positions for the requested mapping.

    Important:
    ``AllenAtlas._get_mapping()`` yields indices into ``brain_atlas.regions``,
    not anatomical region IDs. Panel b stores actual Cosmos region IDs after
    ``BrainRegions.remap``. Converting the mapped indices back through
    ``brain_atlas.regions.id`` makes panels a and b use the same IDs, labels,
    and canonical Allen colors.
    """
    xyz_i = brain_atlas.bc.xyz2i(xyz_m, mode=mode)
    inds = brain_atlas._lookup_inds(xyz_i)

    allen_label_indices = brain_atlas.label.flat[inds]
    mapped_region_indices = np.asarray(
        brain_atlas._get_mapping(mapping=mapping)[allen_label_indices],
        dtype=np.int64,
    )

    region_ids = np.asarray(brain_atlas.regions.id, dtype=np.int64)
    return region_ids[mapped_region_indices].astype(int)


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
            rids[valid_xyz] = _xyz_to_region_ids(
                brain_atlas,
                xyz_eval[valid_xyz],
                mapping=mapping,
                mode="clip",
            )

        non_root = valid_xyz.copy()
        for excluded in EXCLUDED_REGION_IDS:
            non_root &= rids != int(excluded)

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
):
    """
    Panel i: z-scored electrophysiological feature heatmap for one probe, in ``ax``, with its
    color bar in ``cax``.

    Columns are electrophysiological features and rows are recording channels.
    Each feature is independently z-scored across valid recording channels.

    Visual conventions:
      - thin borders separate every feature column
      - thicker borders separate feature groups
      - rows are drawn at their distance along the probe (Neuropixels 1.0: two channels every
        20 um, so 10 um per channel row); excluded rows (outside the brain) stay as grey gaps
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
        rids[valid_xyz] = _xyz_to_region_ids(
            brain_atlas,
            xyz_eval[valid_xyz],
            mapping=mapping,
            mode="clip",
        )

    keep = valid_xyz.copy()
    root_ids = _root_region_ids(brain_atlas)
    if root_ids:
        keep &= ~np.isin(
            rids,
            np.asarray(sorted(root_ids), dtype=int),
        )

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

    # Symmetric robust color range so rare outliers do not dominate.
    finite_abs = np.abs(z[np.isfinite(z)])
    vmax = float(np.nanpercentile(finite_abs, 99)) if finite_abs.size else 1.0
    vmax = max(vmax, 1.0)

    # Rows at their distance along the probe, from the first to the last kept channel.
    first, last = int(valid_indices.min()), int(valid_indices.max())
    z_rows = np.full((last - first + 1, z.shape[1]), np.nan)
    z_rows[valid_indices - first] = z
    top_um, bottom_um = first * CHANNEL_ROW_UM, (last + 1) * CHANNEL_ROW_UM
    cmap = plt.get_cmap("RdBu_r").copy()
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

    display_labels = [
        DISPLAY_FEATURE_NAMES.get(feat, feat)
        for feat in selected_features
    ]
    ax.set_xticks(np.arange(len(selected_features)))
    ax.set_xticklabels(
        display_labels,
        rotation=45,
        ha="right",
        rotation_mode="anchor",
        fontsize=6,
    )

    # No channel ticks: a vertical scale bar gives the distance along the probe.
    ax.set_yticks([])
    ax.tick_params(axis="y", left=False, labelleft=False)
    ax.set_ylabel("Depth along the probe", labelpad=24)  # clear of the scale bar and its label
    bar_x = -0.5 - 0.35
    ax.plot([bar_x, bar_x], [bottom_um, bottom_um - SCALE_BAR_UM], color="black", lw=1.5,
            solid_capstyle="butt", clip_on=False)
    ax.text(bar_x - 0.2, bottom_um - SCALE_BAR_UM / 2, f"{SCALE_BAR_UM / 1000:g} mm",
            rotation=90, ha="right", va="center", fontsize=6, clip_on=False)
    ax.set_xlim(-0.5, z.shape[1] - 0.5)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Electrophysiological feature")

    # Put the title clearly above the feature-group labels.
    ax.set_title(
        "Z-scored feature profiles along one probe",
        fontsize=8,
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
            fontsize=6,
            fontweight="bold",
            linespacing=1.0,
            clip_on=False,
        )
        left = right

    cbar = fig.colorbar(
        im,
        cax=cax,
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
    """Top-left: representative LFP and time-resolved RMS computation."""
    fs = 2500.0
    duration = 0.60
    t = np.arange(
        int(fs * duration)
    ) / fs

    rng = np.random.default_rng(4)

    # Slow LFP-like signal with several oscillatory components and weak noise.
    signal = (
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
        "Local field potential signal (2.5 kHz)",
        pad=2,
    )
    ax.set_ylabel("Amplitude [a.u.]")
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


def _draw_panel_d_ap_rms(ax):
    """Top-middle: AP-band signal and time-resolved RMS computation."""
    fs = 30_000.0
    duration = 0.020
    t = np.arange(
        int(fs * duration)
    ) / fs

    rng = np.random.default_rng(7)

    # Fast AP-band activity with an envelope change so the RMS trace has visible
    # temporal structure.
    envelope = (
        0.72
        + 0.48 * np.exp(
            -0.5
            * ((t - 0.0105) / 0.0022) ** 2
        )
    )

    fast_signal = (
        0.15 * rng.standard_normal(
            len(t)
        )
        + 0.105 * np.sin(
            2 * np.pi * 720.0 * t
        )
        + 0.045 * np.sin(
            2 * np.pi * 1850.0 * t + 0.5
        )
    )
    signal = envelope * fast_signal

    # 1-ms window for a schematic AP RMS time series.
    rms_trace = _rolling_rms(
        signal,
        window_samples=round(
            0.001 * fs
        ),
    )

    time_ms = t * 1000

    ax.plot(
        time_ms,
        signal,
        color="black",
        lw=0.55,
        label="Action potential",
    )
    ax.plot(
        time_ms,
        rms_trace,
        color="tab:orange",
        lw=1.05,
        label="Root mean square (1 ms)",
    )
    ax.axhline(
        0,
        color="0.55",
        lw=0.4,
    )

    ax.set_title(
        "Action potential signal (30 kHz)",
        pad=2,
    )
    ax.set_ylabel("Amplitude [a.u.]")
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


def _draw_panel_d_alpha(ax):
    """
    Bottom-middle: alpha_mean / alpha_std.

    The plotted quantity is the per-spike localization magnitude. The mean and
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
        "Mean spike magnitude",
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
        "Spike\nmagnitude SD",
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
    ax.set_xlabel("Spike magnitude")
    ax.set_ylabel("Density")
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
    # Level with the title of the heatmap beside it, whose axes have the same top and height.
    ax.set_title(
        "Average spike waveform",
        fontsize=8,
        y=TITLE_Y_ROW3,
        pad=0,
    )
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Normalized amplitude")
    ax.spines[["top", "right"]].set_visible(False)


# -----------------------------------------------------------------------------
# Layout
# -----------------------------------------------------------------------------
#
#   row 1   a  3D render of the neurons      b  sagittal / coronal / horizontal projections
#   row 2   c  channel sampling density      e  LFP signal              f  AP signal
#           d  neuron sampling density       g  LFP power spectrum      h  spike magnitudes
#   row 3   i  feature profiles along one probe                         j  average spike waveform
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
    "ap_rms": (4.872, 2.609, 1.454, 1.118),
    "lfp_psd": (2.911, 4.198, 1.454, 1.118),
    "alpha": (4.872, 4.198, 1.454, 1.118),
}
HEATMAP_BOX = (0.50, 6.28, 8 * 0.37, 1.22)  # eight feature columns of 0.37 in
COLORBAR_BOX = (0.50 + 8 * 0.37 + 0.07, 6.28, 0.065, 1.22)
WAVEFORM_BOX = (4.62, 6.28, 1.66, 1.22)  # same top and height as the heatmap

# Panel b's legend, in the order of the Cosmos hierarchy
COSMOS_LEGEND = ["Isocortex", "OLF", "HPF", "CTXsp", "CNU", "TH", "HY", "MB", "HB", "CB"]


def _ax_at(fig, box):
    """Axes at ``box`` = (x, y, width, height) inches from the top left of the page."""
    W, H = PAGE_IN
    x, y, w, h = box
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def _add_panel_label(ax, label: str, y: float = 1.04):
    panel_label(ax, label)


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
    Figure 1:
      a. 3D render of every neuron in the brain.
      b. The neurons in sagittal, coronal and horizontal projections.
      c. Recording-channel sampling density by brain region.
      d. Sorted-neuron sampling density by brain region.
      e-h, j. Cartoons explaining representative signal and waveform features.
      i. Z-scored channel-by-feature heatmap for one random non-root probe.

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
                _xyz_to_region_ids(
                    brain_atlas,
                    xyz_valid,
                    mapping=mapping,
                    mode="clip",
                )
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
    # Panel i: one reproducibly random probe for the z-scored heatmap
    # ------------------------------------------------------------------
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

    random_pid = str(pids[random_probe_idx])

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
    acronyms = list(np.asarray(brain_atlas.regions.acronym, dtype=str))
    legend = [
        (acr, _region_color(brain_atlas, int(brain_atlas.regions.id[acronyms.index(acr)])))
        for acr in COSMOS_LEGEND
    ]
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
    _draw_panel_d_ap_rms(signal_axes["ap_rms"])
    _draw_panel_d_lfp_psd(signal_axes["lfp_psd"])
    _draw_panel_d_alpha(signal_axes["alpha"])

    # Row 3: those features along a representative probe, and the waveform features.
    ax_heat = _ax_at(fig, HEATMAP_BOX)
    panel_i_axes = _plot_probe_feature_panel(
        fig,
        ax_heat,
        _ax_at(fig, COLORBAR_BOX),
        pid=random_pid,
        probe_ephys=ephys[random_probe_idx],
        probe_xyz=probe_positions[random_probe_idx],
        feature_list=feature_list,
        brain_atlas=brain_atlas,
        mapping=mapping,
        mirror_fn=mirror_fn,
    )
    ax_wave = _ax_at(fig, WAVEFORM_BOX)
    _draw_panel_d_waveform(ax_wave)

    _add_panel_label(ax_render, "a")
    _add_panel_label(list(projection_axes.values()), "b")
    _add_panel_label(ax_ch, "c")
    _add_panel_label(ax_unit, "d")
    _add_panel_label(signal_axes["lfp_rms"], "e")
    _add_panel_label(signal_axes["ap_rms"], "f")
    _add_panel_label(signal_axes["lfp_psd"], "g")
    _add_panel_label(signal_axes["alpha"], "h")
    _add_panel_label(panel_i_axes[0], "i")
    _add_panel_label(ax_wave, "j")

    fig.align_ylabels([ax_ch, ax_unit])
    place_panel_labels(fig, rows=["ab", "cef", "d", "gh", "ij"])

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
    # Figure 1 now downloads/reads the same cell aggregates used by the
    # unit-level encoder preparation code and builds its own cosmos.npy/pids.npy/xyz.npy
    # cache. Large waveform/ACG files are not needed for this figure.
    unit_data_root: Path = DATA_DIR
    unit_project: str = UNIT_PROJECT_DEFAULT
    # Per release: the cached unit arrays depend on which insertions the QC filter leaves out.
    unit_cache_dir: Path = FIGURES_DIR / f"figure1_unit_metadata_{CHANNEL_MODEL_TAG}"
    download_unit_data: bool = True
    overwrite_unit_cache: bool = False
    one_base_url: str = "https://alyx.internationalbrainlab.org"

    # The brain surface of panel a depends only on the atlas, so one cache serves every release.
    surface_cache_path: Path = FIGURES_DIR / f"figure1_brain_surface_v{_neuron_map.SURFACE_VERSION}.vtp"

    output_path: Path = FIGURES_DIR / "figure1_dataset_summary_cosmos_features_ibl_style.pdf"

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

    # Keep this variable alive intentionally: Figure 1 does not currently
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
    unit_cosmos_path, unit_pids_path, unit_xyz_path = prepare_figure1_unit_metadata(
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

    print(f"[figure 1] saved {cfg.output_path}")


if __name__ == "__main__":
    main()
