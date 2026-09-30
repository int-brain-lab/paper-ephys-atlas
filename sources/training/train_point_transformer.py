
# %%
import logging
import os
import time
from pathlib import Path
import pandas as pd
from ephysatlas.anatomy import ClassifierAtlas

# %%

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
)
logger = logging.getLogger(__name__)

# %% configuration -- edit here, nothing else
SAVE_DIR = Path(os.environ.get(
    "PT_SAVE_DIR",
    "/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/pt_txf_output"))
# The same W37 splits are committed in sources/training/splits/2026_W37 and are
# regenerated exactly by make_train_val_test_split.py (see README.md).
SPLIT_DIR = Path(os.environ.get(
    "PT_SPLIT_DIR",
    "/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/splits_dir"))
CELL_AGG_DIR = Path(os.environ.get(
    "PT_CELL_AGG_DIR",
    "/home/pranavrai/ea_active/ibl_neuropixel_brainwide_01/cells_aggregates"))
CHANNELS_PQT = Path(os.environ.get(
    "PT_CHANNELS_PQT",
    "/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/ea_active/2026_W37/agg_full/channels.pqt"))

# One training run per seed; index in this list names the output subdirectory.
SEED = int(os.environ.get("PT_SEED", 42))

# Feed the planned target location to the model? The reference recipe sets
# --use_target_loc (True). False is the paper's "no target" ablation: the model
# keeps waveform/ACG/stPC and the point-cloud geometry, but loses the spatial
# PRIOR of where the probe was aimed. The dataset still computes target_xyz
# either way; this only decides whether it reaches the model.
USE_TARGET_LOC = os.environ.get("PT_USE_TARGET_LOC", "1") == "1"

# Feed the stLFP stream to the model? The reference recipe sets --exclude_stlfp,
# i.e. False. The dataset ALWAYS loads and returns stLFP regardless; this flag
# only decides whether the model gets an encoder for it. Flipping it to True and
# retraining is the whole change — no dataset edits, no re-extraction.
USE_STLFP = False

# Simulated-probe augmentation. These are the reference's argparse DEFAULTS
# (train.py:310-315) — models_training_point_transformer.py never mentions them,
# so the recipe trains on ~50% synthetic probes without saying so.
# P_SIM = 0.0 restores conventional epochs (one pass over the real probes).
P_SIM = 0.5
N_SIM = 2000
SIM_R_MM = 0.5

# How to treat the two non-tissue classes that coordinate-derived labels produce.
# Deriving labels from ClassifierAtlas gives 13 Cosmos classes: the 11 real
# regions plus void (197 neurons) and void_fluid (218). Under inverse-frequency
# weighting those two draw 33.8x and 44.5x, against 0.39 for Isocortex — a 114x
# spread on ~240 neurons of doubtful localisation.
#
#   "all13"       keep both, select on macro_f1_no_root (reference behaviour,
#                 which masks ONLY root — so void/void_fluid steer selection)
#   "mask_metric" keep both as classes and train on them, but exclude them from
#                 the selection metric alongside root
#   "drop11"      remove both from label2idx AND drop their neurons from the
#                 splits — closest to the reference, which discards void
#
# Settled 2026-09-18 by a three-way sweep (run_class_mode_sweep.py).
# On the common metric — macro-F1 over the same 10 real regions —
# all13 0.7065 / mask_metric 0.7017 / drop11 0.6781, with test accuracy
# 0.7472 / 0.7582 / 0.7501. Keeping the neurons is what matters: drop11 removes
# 241 of them and loses ~3 points. all13 and mask_metric are within run-to-run
# noise of each other; mask_metric is chosen because void (predicted 0 times on
# test) and void_fluid (18 times, none correct) should not steer which epoch is
# saved. The sweep runner overrides this via PT_CLASS_MODE.
CLASS_MODE = os.environ.get("PT_CLASS_MODE", "mask_metric")
assert CLASS_MODE in ("all13", "mask_metric", "drop11"), CLASS_MODE

# Classes excluded from the SELECTION metric. root is always excluded, matching
# metric=macro_f1_no_root. These are also the classes reported separately at
# test time so all three modes can be compared on the same 10 real regions.
NON_TISSUE = ("void", "void_fluid")
METRIC_EXCLUDE = ("root",) + (NON_TISSUE if CLASS_MODE == "mask_metric" else ())

# "pt"  = the Point Transformer U-Net (the reference run_048_arch recipe)
# "mlp" = the paper's run_048_mlp baseline, which is that same recipe plus
#         only --mlp_classifier. That flag skips construction of enc1-3/dec1-3
#         entirely (model.py:917-921, :970-974): fused per-neuron features go straight
#         to the classifier. 940K params vs 2.21M.
#
# Same data, same labels, same losses, same recipe — so the difference between the
# two IS the value of point-cloud spatial reasoning. Note the MLP still receives
# target_xyz at fusion, so it keeps the spatial PRIOR; what it loses is the ability
# to look at neighbouring neurons. probe_xyz is passed but unused.
MODEL_VARIANT = os.environ.get("PT_MODEL_VARIANT", "pt")
assert MODEL_VARIANT in ("pt", "mlp"), MODEL_VARIANT


def build_label_mapping_from_pqt(pqt_path: str | Path,
                                  exclude_root: bool = False) -> dict[str, int]:
    """Build Cosmos label mapping from a clusters parquet file."""
    brain_atlas = ClassifierAtlas()
    br = brain_atlas.regions
    df = pd.read_parquet(CELL_AGG_DIR / "clusters_good.table.pqt")
    aids = brain_atlas.get_labels(
            df.loc[:, ["x", "y", "z"]].values, mode="clip"
        )
    cosmos = br.id2acronym(aids, mapping="Cosmos")
    cosmos_set = set(cosmos.tolist())
    if CLASS_MODE == "drop11":
        # Remove the classes entirely. Their neurons are dropped from the splits
        # too (see DROPPED_ROWS below) — leaving them in with no class would send
        # them through the reference's .get(c, 0) fallback and silently relabel
        # them as CB.
        cosmos_set -= set(NON_TISSUE)
    return {lab: i for i, lab in enumerate(sorted(cosmos_set))}


def _load_split_pids(name):
    pids = (SPLIT_DIR / f"{name}.txt").read_text().split()
    valid = [p for p in pids if p in set(all_pids)]
    return valid

label2idx = build_label_mapping_from_pqt(CELL_AGG_DIR / "clusters_good.table.pqt")

n_classes = len(label2idx)

# %%
## Get the train test split
all_pids = pd.read_parquet(CELL_AGG_DIR / "clusters_good.table.pqt", columns=["pid"])["pid"].unique().tolist()



from dataclasses import dataclass

import numpy as np

GOOD = pd.read_parquet(CELL_AGG_DIR / "clusters_good.table.pqt",
                       columns=["pid", "cluster_id"])
ALL_CLUSTERS = pd.read_parquet(CELL_AGG_DIR / "clusters.table.pqt",
                               columns=["pid", "cluster_id"])

# %%
def build_good_to_clusters(good: pd.DataFrame,
                           all_clusters: pd.DataFrame) -> np.ndarray:
    """Map every good-cluster row onto its row in the full clusters table.

    The good table is a subset of the full table, but the two are NOT row
    aligned, so the ACG / waveform arrays (indexed by the full table) cannot be
    sliced with good-row indices directly.

    Args:
        good: clusters_good.table.pqt with at least ["pid", "cluster_id"].
        all_clusters: clusters.table.pqt with at least ["pid", "cluster_id"].

    Returns:
        (len(good),) int64 — for each good row, its index in ``all_clusters``.
        ``merge(how="left")`` preserves the left frame's order, so element i of
        the result corresponds to row i of ``good``.
    """
    indexed = all_clusters.assign(_row=np.arange(len(all_clusters)))
    merged = good.merge(indexed, on=["pid", "cluster_id"], how="left")
    if merged["_row"].isna().any():
        n_missing = int(merged["_row"].isna().sum())
        raise ValueError(
            f"{n_missing} good clusters have no row in clusters.table.pqt; "
            "the two tables are out of sync")
    return merged["_row"].to_numpy(dtype=np.int64)


GOOD_TO_CLUSTERS = build_good_to_clusters(GOOD, ALL_CLUSTERS)
logger.info("Mapped %d good rows into clusters-row space", len(GOOD_TO_CLUSTERS))


# Get the list of usable PIDS.
CHANNEL_PIDS = set(
    pd.read_parquet(CHANNELS_PQT, columns=["x_target"])
    .index.get_level_values("pid")
    .unique()
    .astype(str)
)
USABLE_PIDS = set(GOOD["pid"].astype(str).unique()) & CHANNEL_PIDS
logger.info("Usable PIDs: %d (good=%d, channels=%d)",
            len(USABLE_PIDS), GOOD["pid"].nunique(), len(CHANNEL_PIDS))

# pid -> positional row indices into good-row space, computed once for all pids.
GOOD_PID_TO_ROWS = {
    str(pid): rows.astype(np.int64)
    for pid, rows in GOOD.groupby(GOOD["pid"].astype(str)).indices.items()
}


# %% ── per-split indices ────────────────────────────────────────────────────
@dataclass
class SplitIndex:
    """Row indices for one train / val / test split.

    Attributes:
        name: split name, one of "train" / "val" / "test".
        pids: probe UUIDs kept for this split, sorted so the layout is
            deterministic across runs and machines.
        rows: (n_neurons,) int64 indices into good-row space, concatenated in
            ``pids`` order. Use for whole-split work — class weights, label
            histograms, feature normalisation statistics.
        pid_to_rows: pid -> its good-row indices. One entry per probe; a probe
            is one point cloud, i.e. one training sample.
    """

    name: str
    pids: list[str]
    rows: np.ndarray
    pid_to_rows: dict[str, np.ndarray]

    def clusters_rows(self) -> np.ndarray:
        """Same neurons as ``rows``, but indexing clusters-row space.

        Use this to slice clusters.acgs_3d.npy / clusters.waveforms_peak.npy;
        use ``rows`` for clusters_good.stpc.npy / clusters_good.stlfp.npy.
        """
        return GOOD_TO_CLUSTERS[self.rows]


def load_split_index(name: str) -> SplitIndex:
    """Read <SPLIT_DIR>/<name>.txt and resolve it to good-row indices.

    PIDs absent from ``USABLE_PIDS`` are dropped and the loss is logged, so a
    wrong path shows up as "train: 0/566 PIDs usable" rather than as an empty
    dataset that trains to nothing.

    Args:
        name: split name, one of "train" / "val" / "test".

    Returns:
        A populated SplitIndex.
    """
    requested = (SPLIT_DIR / f"{name}.txt").read_text().split()
    pids = sorted(p for p in requested if p in USABLE_PIDS)
    if not pids:
        raise ValueError(
            f"split '{name}' resolved to 0 usable PIDs out of {len(requested)}; "
            f"check SPLIT_DIR={SPLIT_DIR} and CELL_AGG_DIR={CELL_AGG_DIR}")

    pid_to_rows = {pid: GOOD_PID_TO_ROWS[pid] for pid in pids}
    rows = np.concatenate([pid_to_rows[pid] for pid in pids])
    logger.info("%-5s: %d/%d PIDs usable, %d neurons",
                name, len(pids), len(requested), len(rows))
    return SplitIndex(name=name, pids=pids, rows=rows, pid_to_rows=pid_to_rows)


SPLITS = {name: load_split_index(name) for name in ("train", "val", "test")}
# %%
train_split = load_split_index("train")

# %% ── checks ──────────────────────────────────────────────────────────────
# Cheap invariants. They cost milliseconds and catch the failure modes that are
# otherwise silent: overlapping splits (leakage) and mis-sized index arrays.
_seen_pids: set[str] = set()
for _split in SPLITS.values():
    assert not (_seen_pids & set(_split.pids)), f"{_split.name} overlaps another split"
    _seen_pids |= set(_split.pids)
    assert len(_split.rows) == sum(len(r) for r in _split.pid_to_rows.values())
    assert _split.rows.max() < len(GOOD)
    assert _split.clusters_rows().max() < len(ALL_CLUSTERS)

# The mapping must round-trip: the (pid, cluster_id) reached via clusters-row
# space has to be the same neuron as the one in good-row space.
_probe = SPLITS["train"].rows[:1000]
assert GOOD.iloc[_probe][["pid", "cluster_id"]].reset_index(drop=True).equals(
    ALL_CLUSTERS.iloc[GOOD_TO_CLUSTERS[_probe]][["pid", "cluster_id"]].reset_index(drop=True)
), "GOOD_TO_CLUSTERS does not round-trip"

logger.info("Split indices OK — %d train / %d val / %d test probes",
            *(len(SPLITS[n].pids) for n in ("train", "val", "test")))


# %% ── per-neuron labels ────────────────────────────────────────────────────
ATLAS = ClassifierAtlas()


def build_neuron_labels(atlas, label2idx: dict[str, int]) -> np.ndarray:
    """Resolve every good cluster to its integer Cosmos class, once.

    Computed for all 108_606 good rows up front so ``__getitem__`` can slice
    ``LABELS[rows]`` instead of re-running an atlas lookup per batch, which is
    what the reference implementation does (dataset.py:1756).

    Labels come from the neuron's coordinates rather than the pqt's ``acronym``
    column: ``get_labels`` -> ``id2acronym`` goes through atlas IDs and so
    preserves array length, whereas the reference's ``acronym2acronym`` silently
    DROPS acronyms the atlas does not know, returning a shorter array than the
    features it is supposed to align with.

    Args:
        atlas: a built ClassifierAtlas (supplies both the volume and .regions).
        label2idx: Cosmos acronym -> class index.

    Returns:
        (108_606,) int64, aligned row-for-row with good-row space.
    """
    xyz = pd.read_parquet(CELL_AGG_DIR / "clusters_good.table.pqt",
                          columns=["x", "y", "z"]).values  # metres, as get_labels expects
    acronyms = atlas.regions.id2acronym(
        atlas.get_labels(xyz, mode="clip"), mapping="Cosmos")

    unknown = sorted(set(acronyms.tolist()) - set(label2idx) - set(NON_TISSUE))
    if unknown:
        # The reference maps unknowns to class 0 (dataset.py:92), silently
        # mislabelling them as whatever sorts first. Fail loudly instead.
        raise ValueError(f"acronyms absent from label2idx: {unknown}")
    # -1 marks a neuron with no class; only reachable under CLASS_MODE="drop11",
    # where those rows are removed from the splits rather than relabelled.
    return np.array([label2idx.get(a, -1) for a in acronyms], dtype=np.int64)


LABELS = build_neuron_labels(ATLAS, label2idx)
logger.info("Labels: %d neurons over %d classes (CLASS_MODE=%s)",
            len(LABELS), n_classes, CLASS_MODE)

# drop11: remove unlabelled neurons from every split. Done here rather than in
# load_split_index because LABELS is not available until after the splits are
# built, and rebuilding is cheaper than reordering the whole script.
if CLASS_MODE == "drop11":
    _before = {k: len(v.rows) for k, v in SPLITS.items()}
    SPLITS = {
        name: SplitIndex(
            name=name,
            pids=[p for p in s.pids if (LABELS[s.pid_to_rows[p]] >= 0).any()],
            rows=s.rows[LABELS[s.rows] >= 0],
            pid_to_rows={p: r[LABELS[r] >= 0]
                         for p, r in s.pid_to_rows.items()
                         if (LABELS[r] >= 0).any()})
        for name, s in SPLITS.items()}
    logger.info("drop11: neurons %s -> %s",
                _before, {k: len(v.rows) for k, v in SPLITS.items()})
    assert (LABELS[np.concatenate([s.rows for s in SPLITS.values()])] >= 0).all()


# %% ── feature arrays ───────────────────────────────────────────────────────
# Split row indices are monotonically
# ascending (clusters_good.table.pqt is sorted by pid), so these reads are
# sequential rather than random gathers.
#
STPC = np.load(CELL_AGG_DIR / "clusters_good.stpc.npy", mmap_mode="r")   # good-row
STLFP = np.load(CELL_AGG_DIR / "clusters_good.stlfp.npy", mmap_mode="r")  # good-row
ACG = np.load(CELL_AGG_DIR / "clusters.acgs_3d.npy", mmap_mode="r")      # clusters-row
WVF = np.load(CELL_AGG_DIR / "clusters.waveforms_peak.npy", mmap_mode="r")  # clusters-row

assert STPC.shape == (len(GOOD), 1000), STPC.shape
assert STLFP.shape == (len(GOOD), 250), STLFP.shape
assert ACG.shape == (len(ALL_CLUSTERS), 10, 201), ACG.shape
assert WVF.shape == (len(ALL_CLUSTERS), 128), WVF.shape
logger.info("Arrays: stpc%s stlfp%s acg%s wvf%s",
            STPC.shape, STLFP.shape, ACG.shape, WVF.shape)


# %% ── checks ───────────────────────────────────────────────────────────────
# Slice one probe through both row spaces and confirm the neuron counts agree.
_pid = SPLITS["train"].pids[0]
_rows = SPLITS["train"].pid_to_rows[_pid]
_crows = GOOD_TO_CLUSTERS[_rows]
assert STPC[_rows].shape == (len(_rows), 1000)
assert ACG[_crows].shape == (len(_rows), 10, 201)
assert WVF[_crows].shape == (len(_rows), 128)

_counts = np.bincount(LABELS[SPLITS["train"].rows], minlength=n_classes)
_idx2label = {v: k for k, v in label2idx.items()}
logger.info("Train label counts: %s",
            {_idx2label[i]: int(c) for i, c in enumerate(_counts)})


# %% ── per-neuron geometry and coordinates ──────────────────────────────────
# Converts CombinedDataset.__init__ lines dataset.py:1648-1665.
#
# Reference reads the channel index and looks (x_um, y_um) up in NP1_geom.npy,
# a file that does not exist here. The pqt carries the same geometry per neuron
# as lateral_um / axial_um, which is also correct for the 47 NP2 probes in the
# aggregates (those are excluded by USABLE_PIDS, being exactly the probes absent
# from channels.pqt).
_geom = pd.read_parquet(
    CELL_AGG_DIR / "clusters_good.table.pqt",
    columns=["channels", "lateral_um", "axial_um", "x", "y", "z"])

CHANNELS = _geom["channels"].to_numpy(np.int32)                  # (108606,) 0-383
CHANNEL_XY_UM = _geom[["lateral_um", "axial_um"]].to_numpy(np.float32)  # (108606, 2)

# TRUE CCF position, metres -> mm (dataset.py:1650-1652). Used ONLY for the
# soft-label atlas lookup, never as a model input: feeding a neuron's actual
# coordinates as a feature would leak the label.
BREGMA_XYZ = _geom[["x", "y", "z"]].to_numpy(np.float32) * 1e3

# Per-channel PLANNED insertion coordinates (dataset.py:1658-1665). This is the
# legitimate spatial prior and the one the model receives as a feature.
_ch = pd.read_parquet(CHANNELS_PQT, columns=["x_target", "y_target", "z_target"])
TARGET_LOC = {
    str(pid): grp.to_numpy(np.float32) * 1e3      # metres -> mm
    for pid, grp in _ch.groupby(level="pid")
}
logger.info("Geometry: %d neurons, target locations for %d probes",
            len(CHANNELS), len(TARGET_LOC))

# Standardization constants for the target-location feature, in mm.
#
# The reference hardcodes these (model.py:377-378) from channels.pqt of the
# 2026_W09 release: mean=[-1.1, -2.3, -5.1], std=[1.6, 2.2, 1.3]. Against W37
# the z mean is off by ~1.8 mm — more than one standard deviation — which would
# centre standardized z at +1.38 instead of 0. Compute them from the data in use
# instead.
#
# TRAIN probes only: these are fitted statistics, and fitting them on val/test
# leaks. The difference is small here (z mean -3.275 vs -3.311 over all probes)
# but the discipline is free.
_train_targets = np.concatenate([TARGET_LOC[pid] for pid in SPLITS["train"].pids])
TARGET_MEAN = _train_targets.mean(axis=0)
TARGET_STD = _train_targets.std(axis=0)
logger.info("Target-loc standardization (mm): mean=%s std=%s",
            np.round(TARGET_MEAN, 3), np.round(TARGET_STD, 3))


def probe_xyz_from_xy(xy_um: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Probe-relative mm from (lateral, axial) micrometres — the shared core.

    Real probes pass each neuron's own channel geometry; simulated probes pass
    the geometry of the channel the sampler assigned them. Splitting this out is
    what lets both use one implementation.

    Args:
        xy_um: (N, 2) lateral/axial micrometres.
        rng: jitter source.

    Returns:
        (N, 3) float32 in mm, z from jitter alone.
    """
    xyz_um = np.zeros((len(xy_um), 3), dtype=np.float32)
    xyz_um[:, :2] = xy_um
    jitter = np.clip(2.0 * rng.standard_normal(xyz_um.shape), -5.0, 5.0)
    return ((xyz_um + jitter) / 1000.0).astype(np.float32)


def probe_xyz(rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Probe-relative coordinates in mm for the given good-rows.

    Converts peak_channel_to_probe_xyz (dataset.py:278-310), but reads the
    geometry from the pqt instead of NP1_geom.npy.

    The cloud is nearly flat: lateral spans 48 um across 4 staggered columns,
    axial spans 3.82 mm down the shank, and z is 0 before jitter. Jitter is not
    really augmentation — many neurons share a peak channel and would otherwise
    sit at identical coordinates, giving the Point Transformer's kNN zero
    distances to work with.

    Args:
        rows: (N,) indices into good-row space.
        rng: source of jitter; pass a seeded Generator for reproducibility.

    Returns:
        (N, 3) float32 in mm.
    """
    return probe_xyz_from_xy(CHANNEL_XY_UM[rows], rng)


def target_xyz(pid: str, rows: np.ndarray) -> np.ndarray:
    """Planned insertion coordinates in mm, looked up at each neuron's channel.

    Converts dataset.py:1815-1818. The reference falls back to the neuron's TRUE
    coordinates when a pid is missing from channels.pqt, silently leaking the
    label; USABLE_PIDS makes that unreachable, and the KeyError here keeps it so.

    Turns the per-CHANNEL table into a per-NEURON feature: each neuron gets the
    planned coordinate of the channel it fired loudest on. Planned, not measured
    — the measured position is the label.

    Args:
        pid: probe UUID.
        rows: (N,) indices into good-row space, all belonging to ``pid``.

    Returns:
        (N, 3) float32 in mm.
    """
    ch_targets = TARGET_LOC[pid]
    channels = CHANNELS[rows]
    # The reference clips here (dataset.py:1817), which would silently hand an
    # out-of-range neuron the LAST channel's coordinate — wrong position, no
    # error, in the one feature that encodes position. Every probe currently has
    # exactly 384 channels and indices run 0-383, so this never fires; raise if
    # that ever stops being true.
    if channels.max() >= len(ch_targets):
        raise IndexError(
            f"{pid}: peak channel {channels.max()} but channels.pqt has only "
            f"{len(ch_targets)} channels for this probe")
    return ch_targets[channels]


# %% ── checks ───────────────────────────────────────────────────────────────
_rng = np.random.default_rng(SEED)
_pid = SPLITS["train"].pids[0]
_rows = SPLITS["train"].pid_to_rows[_pid]
_p, _t = probe_xyz(_rows, _rng), target_xyz(_pid, _rows)
assert _p.shape == _t.shape == (len(_rows), 3)
logger.info("probe_xyz  span (mm): x=%.4f y=%.4f z=%.4f",
            *(np.ptp(_p[:, i]) for i in range(3)))
logger.info("target_xyz span (mm): x=%.4f y=%.4f z=%.4f",
            *(np.ptp(_t[:, i]) for i in range(3)))


# %% ── feature transforms ───────────────────────────────────────────────────
# Reuse the reference transforms directly — they are pure functions of their
# arguments, they import cleanly (the missing NP1_geom.npy is only touched
# lazily inside get_np1_geometry), and they define the contract the
# architecture was trained against, so reimplementing them only risks drift.
#
#   normalize_waveforms   dataset.py:339-346  per-neuron max-abs -> [-1, 1].
#                         Raw waveforms are in VOLTS (abs-max ~1e-4), so this
#                         is what makes them usable; it also discards absolute
#                         amplitude, leaving the model only the shape.
#   peak_align_waveforms  dataset.py:349-368  roll each trace so its largest
#                         |sample| sits at index 40, zeroing the wrap. Removes
#                         spike-time jitter; |max| handles trough- and
#                         peak-first spikes alike.
#   half_acg              dataset.py:611-616  the ACG is symmetric about zero
#                         lag, so bins [:101] are dropped: (10, 201)->(10, 100).
#
# NOT reused — both are usable, these are choices rather than forced rewrites:
#
#   peak_channel_to_probe_xyz  raises on call because NP1_geom.npy is absent,
#                              but get_np1_geometry caches in a module global,
#                              so `dataset._NP1_GEOM = trace_header(version=1)`
#                              revives it (verified). Our probe_xyz is preferred
#                              anyway: it takes an explicit rng, so a batch can
#                              be reproduced, where the reference jitters with
#                              global np.random; and reading lateral_um/axial_um
#                              per neuron stays correct if an NP2 probe ever
#                              enters a split, where the reference assumes NP1
#                              for every probe.
#
#   acronym_to_cosmos_idx      does NOT drop rows on this data — verified
#                              108_606 in -> 108_606 out. (Its ismember only
#                              drops acronyms the region table has never seen,
#                              and every acronym here came from the atlas; the
#                              hazard is latent, not active.) We replace it
#                              because the pqt's acronym column cannot separate
#                              void_fluid from void — that split exists only in
#                              the ClassifierAtlas volume, so labels have to come
#                              from coordinates. LABELS is also computed once
#                              instead of per batch (dataset.py:1756), and raises
#                              on an unknown acronym where the reference silently
#                              maps it to class 0.
from spike_ephys.pt_segmentation.dataset import (
    half_acg,
    normalize_waveforms,
    peak_align_waveforms,
)


def probe_features(rows: np.ndarray) -> tuple[np.ndarray, ...]:
    """Slice and transform one probe's features (dataset.py:1694-1752).

    Casts float16 -> float32 here rather than at load, so the memmaps stay on
    disk. nan_to_num mirrors the reference (dataset.py:1731); no NaNs were found
    in these arrays, but ~2.5% of ACG rows are all-zero and stay that way.

    stLFP is returned whether or not USE_STLFP is set: keeping it in the sample
    costs 250 floats per neuron and means enabling the stream later is a model
    change alone.

    Args:
        rows: (N,) indices into good-row space, all from one probe.

    Returns:
        wvf (N, 128), acg (N, 10, 100), stlfp (N, 250), stpc (N, 1000) — float32.
    """
    crows = GOOD_TO_CLUSTERS[rows]
    wvf = np.nan_to_num(np.asarray(WVF[crows], dtype=np.float32), nan=0.0)
    wvf = peak_align_waveforms(normalize_waveforms(wvf))
    acg = half_acg(np.asarray(ACG[crows], dtype=np.float32))
    stlfp = np.asarray(STLFP[rows], dtype=np.float32)
    stpc = np.asarray(STPC[rows], dtype=np.float32)
    return wvf, acg, stlfp, stpc


# %% ── checks ───────────────────────────────────────────────────────────────
_w, _a, _l, _s = probe_features(_rows)
assert _w.shape == (len(_rows), 128) and _a.shape == (len(_rows), 10, 100)
assert _l.shape == (len(_rows), 250) and _s.shape == (len(_rows), 1000)
assert np.abs(_w).max() <= 1.0 + 1e-6
# Every waveform's peak must land on sample 40.
assert (np.argmax(np.abs(_w), axis=1) == 40).all()
logger.info("probe_features: wvf%s acg%s stlfp%s stpc%s  |wvf|max=%.3f  zero-acg rows=%d",
            _w.shape, _a.shape, _l.shape, _s.shape, np.abs(_w).max(),
            int((_a == 0).all(axis=(1, 2)).sum()))


# %% ── soft labels ──────────────────────────────────────────────────────────
# Reused from the reference (dataset.py:144-180, volume built at :103-141).
# --use_soft_labels is in ARCH_HPARAMS, so this is live.
#
# Rather than a one-hot target, each neuron gets a probability DISTRIBUTION over
# regions, read from a Gaussian-smoothed version of the atlas annotation volume
# at that neuron's TRUE coordinates. Near a boundary the target is genuinely
# mixed, which stops the loss punishing a confusion the localisation error makes
# unavoidable. This is the one place BREGMA_XYZ is used — as a label, never a
# feature.
#
# Cost: the volume is (528, 456, 320, 13) float32 = 3.7 GB and ~15 s to build
# (one gaussian_filter per class over 77 M voxels). It is built lazily on first
# call and cached in dataset._SOFT_VOLUME_CACHE, keyed on (id(ba), mapping) —
# note the key does NOT include label2idx, so a second mapping with the same
# atlas object would silently reuse the wrong volume. One label2idx here, so
# that is not a live risk.
#
# All 13 of our classes appear in the ClassifierAtlas Cosmos volume (verified:
# CB CNU CTXsp HB HPF HY Isocortex MB OLF TH root void void_fluid), so every
# output unit gets real probability mass. With a stock AllenAtlas, void_fluid
# would be absent and its column would be zero at every voxel.
from spike_ephys.pt_segmentation.dataset import bregma_to_soft_labels

_t0 = time.time()
_soft_probe = bregma_to_soft_labels(BREGMA_XYZ[:1], label2idx, ATLAS)
logger.info("Soft-label volume built in %.1fs, %d classes", time.time() - _t0,
            _soft_probe.shape[1])


# %% ── minimum point-cloud size ─────────────────────────────────────────────
MIN_N = 20


def tile_to_min(arrays: list[np.ndarray], min_n: int = MIN_N) -> list[np.ndarray]:
    """Repeat a probe's neurons until there are at least ``min_n`` of them.

    Converts dataset.py:1757-1766. The Point Transformer downsamples by stride
    [1, 4, 4], so a probe with a handful of neurons would reach the bottleneck
    with fewer points than the kNN needs. Tiling duplicates neurons rather than
    inventing them: the extra points carry no new information but keep the
    U-Net's geometry valid.

    Every array is tiled with the SAME repeat count and truncated to the same
    length, so slot alignment is preserved — that is the whole point of taking
    them as one list.

    Args:
        arrays: per-neuron arrays, all with the same leading dimension N.
        min_n: floor on N.

    Returns:
        The arrays unchanged when N >= min_n, otherwise tiled to exactly min_n.
    """
    n = len(arrays[0])
    if n >= min_n or n == 0:
        return arrays
    rep = int(np.ceil(min_n / n))
    return [np.tile(a, (rep,) + (1,) * (a.ndim - 1))[:min_n] for a in arrays]


# %% ── checks ───────────────────────────────────────────────────────────────
_soft = bregma_to_soft_labels(BREGMA_XYZ[_rows], label2idx, ATLAS)
assert _soft.shape == (len(_rows), n_classes)
assert np.allclose(_soft.sum(axis=1), 1.0, atol=1e-5), "soft rows must sum to 1"
# A confident neuron sits deep inside one region; a boundary neuron is mixed.
logger.info("soft labels: max prob per neuron  min=%.3f median=%.3f max=%.3f",
            _soft.max(1).min(), np.median(_soft.max(1)), _soft.max(1).max())

# Tiling must lift a small probe to exactly MIN_N and keep every slot aligned.
_small = [a[:7] for a in (_w, _a, _s, LABELS[_rows][:7])]
_tiled = tile_to_min(_small)
assert all(len(a) == MIN_N for a in _tiled), [len(a) for a in _tiled]
assert (_tiled[3][:7] == _small[3]).all() and (_tiled[3][7:14] == _small[3]).all()
logger.info("tile_to_min: 7 neurons -> %d, slots aligned", len(_tiled[0]))


# %% ── one probe: the full sample ───────────────────────────────────────────
# Converts CombinedDataset.__getitem__ (dataset.py:1688-1822).
#
# Both augmentations are reused as-is. Caveat: they draw from GLOBAL np.random,
# not a passed Generator, so a probe assembled with augment=True is not
# reproducible from SEED alone. Left as the reference has it.
#
#   random_neuron_dropout  dataset.py:663-672  drop a random 10-20% of neurons
#                          (never below 20). Teaches the U-Net that yield varies
#                          between insertions, so it cannot rely on a probe
#                          having a particular density.
#   augment_probe_xyz      dataset.py:636-660  2 um jitter, 50% mirror of the
#                          lateral axis, +/-5% scale. Small on purpose: the probe
#                          space is only 0.048 x 3.82 mm.
from spike_ephys.pt_segmentation.dataset import (
    augment_probe_xyz,
    random_neuron_dropout,
)


# Slot names in get_probe's return order. Index by name rather than position
# when feeding the model, so USE_STLFP is the only thing that decides whether
# the stLFP encoder is built and fed.
# The 8 slots run_epoch expects, in its feature_type="all" order (train.py:147-160).
# This layout is NOT free to change: run_epoch reads target_loc as batch[-1], so
# appending anything here silently feeds it the wrong tensor.
SLOTS = ("probe_xyz", "wvf", "acg", "stlfp", "stpc", "labels", "soft", "target_xyz")

# Evaluation-only layout: good-row indices appended so predictions can be traced
# back to the source tables. Never handed to run_epoch — see ProbeDataset.
EVAL_SLOTS = SLOTS + ("rows",)

# The feature streams the model actually encodes. Flip USE_STLFP to retrain with
# stLFP; nothing else changes.
MODEL_FEATURES = ("wvf", "acg", "stpc") + (("stlfp",) if USE_STLFP else ())


def get_probe(pid: str, rows: np.ndarray, augment: bool,
              rng: np.random.Generator) -> tuple[np.ndarray, ...]:
    """Assemble one probe's point cloud — one training sample.

    Returns all 8 slots in the reference's order, stLFP included, regardless of
    USE_STLFP. The reference does the same and drops the stream at the model
    (model.py:747-748) rather than at the dataset. Keeping that split means
    training WITH stLFP later is a model change only — no dataset edit, no
    re-extraction, and the sample layout never depends on a flag.

    Step order follows the reference and matters:
      1. slice features and labels
      2. tile up to MIN_N, so soft labels are computed for the padded set
      3. soft labels from the (tiled) TRUE coordinates
      4. dropout, reindexing every slot together — including soft
      5. probe_xyz from the SURVIVING neurons, then jitter/flip/scale

    ``rows`` rides along through tiling and dropout, so probe_xyz and target_xyz
    stay aligned with whichever neurons survived without either function needing
    to know augmentation happened.

    Args:
        pid: probe UUID.
        rows: (N,) indices into good-row space for this probe.
        augment: True for train, False for val/test.
        rng: jitter source for probe_xyz.

    Returns:
        (probe_xyz, wvf, acg, stlfp, stpc, labels, soft, target_xyz, rows), all
        sharing one leading dimension.

        ``rows`` is the good-row index of each neuron AFTER tiling and dropout,
        so it is the only way back from a batch to the source tables. Without it
        BREGMA_XYZ[...] cannot be aligned to a batch: tile_to_min changes N for
        probes under MIN_N (5 test / 7 val / 34 train probes here), and a
        1-neuron probe arrives as 20 identical rows. Repeated indices are also
        what lets a caller spot and drop those duplicates.
    """
    wvf, acg, stlfp, stpc = probe_features(rows)
    labels, bregma = LABELS[rows], BREGMA_XYZ[rows]

    rows, wvf, acg, stlfp, stpc, labels, bregma = tile_to_min(
        [rows, wvf, acg, stlfp, stpc, labels, bregma])

    soft = bregma_to_soft_labels(bregma, label2idx, ATLAS)

    if augment:
        rows, wvf, acg, stlfp, stpc, labels, soft = random_neuron_dropout(
            rows, wvf, acg, stlfp, stpc, labels, soft)

    points = probe_xyz(rows, rng)
    if augment:
        points = augment_probe_xyz(points)

    return points, wvf, acg, stlfp, stpc, labels, soft, target_xyz(pid, rows), rows


# %% ── checks ───────────────────────────────────────────────────────────────
# get_probe always returns the 9-slot EVAL layout; ProbeDataset truncates to the
# 8 that run_epoch expects unless return_rows=True.
for _aug in (False, True):
    _out = get_probe(_pid, SPLITS["train"].pid_to_rows[_pid], _aug, _rng)
    _n = len(_out[0])
    assert len(_out) == len(EVAL_SLOTS)
    assert all(len(a) == _n for a in _out), [len(a) for a in _out]
    assert _n >= MIN_N
    logger.info("get_probe(augment=%-5s): N=%3d  %s", _aug, _n,
                {k: (a.shape[1:] or "()") for k, a in zip(EVAL_SLOTS, _out)})
logger.info("MODEL_FEATURES (USE_STLFP=%s): %s", USE_STLFP, MODEL_FEATURES)

# Val must be deterministic: no dropout, no flip, only probe_xyz jitter.
_a = get_probe(_pid, SPLITS["train"].pid_to_rows[_pid], False, np.random.default_rng(0))
_b = get_probe(_pid, SPLITS["train"].pid_to_rows[_pid], False, np.random.default_rng(0))
assert all(np.array_equal(x, y) for x, y in zip(_a, _b)), "augment=False not deterministic"
logger.info("get_probe(augment=False) is reproducible for a fixed rng")


# %% ── Dataset and DataLoader ───────────────────────────────────────────────
# Converts the class wrapper around __getitem__ plus train.py:103-104 and
# train.py:765-772.
import torch
from torch.utils.data import DataLoader, Dataset


class ProbeDataset(Dataset):
    """One split's probes, each __getitem__ returning one point cloud.

    __len__ is the number of PROBES, not neurons — a probe is the training
    sample. N varies per probe (11-295 here), which is why batch_size must be 1.

    Args:
        split: the SplitIndex naming which probes belong to this dataset.
        augment: True for train, False for val/test.
        seed: base seed for the probe_xyz jitter generator.
    """

    def __init__(self, split: SplitIndex, augment: bool, seed: int = SEED,
                 return_rows: bool = False):
        self.split = split
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        # return_rows appends the good-row indices as a 9th slot. Only for the
        # prediction pass in evaluate_test: run_epoch reads target_loc as
        # batch[-1], so a 9-slot batch would hand it `rows` instead.
        self.return_rows = return_rows

    def __len__(self) -> int:
        return len(self.split.pids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        pid = self.split.pids[idx]
        arrays = get_probe(pid, self.split.pid_to_rows[pid], self.augment, self.rng)
        if not self.return_rows:
            arrays = arrays[:len(SLOTS)]
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in arrays)


def collate_single(batch: list) -> tuple[torch.Tensor, ...]:
    """Unwrap the single-probe list the DataLoader hands back (train.py:103-104).

    With batch_size=1 there is nothing to collate: one batch IS one probe. The
    default collate would add a leading dimension of 1, which every downstream
    shape assumes is absent.
    """
    return batch[0]


def make_loader(dataset: Dataset, shuffle: bool) -> DataLoader:
    """Build a loader (train.py:765-772).

    num_workers=4 forks AFTER the 3.7 GB soft-label volume is built, so the
    workers share it copy-on-write instead of building one each. Keep the warm-up
    call above this line.

    Workers need distinct RNG state, since the samplers draw from global
    np.random. Verified that torch 2.14 seeds both np.random and random per
    worker, so no worker_init_fn is required.

    Args:
        dataset: ProbeDataset or MixedDataset.
        shuffle: True for train only; val/test keep a fixed order. Ignored in
            effect for MixedDataset, which samples randomly regardless of idx.
    """
    return DataLoader(dataset, batch_size=1, shuffle=shuffle,
                      collate_fn=collate_single, num_workers=4)


val_loader = make_loader(ProbeDataset(SPLITS["val"], augment=False), shuffle=False)
test_loader = make_loader(ProbeDataset(SPLITS["test"], augment=False), shuffle=False)


# %% ── checks ───────────────────────────────────────────────────────────────
_batch = next(iter(val_loader))
assert len(_batch) == len(SLOTS)
assert all(t.shape[0] == _batch[0].shape[0] for t in _batch)
logger.info("val batch: N=%d  %s", _batch[0].shape[0],
            {k: tuple(t.shape[1:]) for k, t in zip(SLOTS, _batch)})
logger.info("dtypes: %s", {k: str(t.dtype) for k, t in zip(SLOTS, _batch)})

# Probes below 4 neurons are skipped by the training loop (train.py:170-172);
# confirm tiling already lifts every probe clear of that.
_sizes = [len(SPLITS[n].pid_to_rows[p]) for n in SPLITS for p in SPLITS[n].pids]
logger.info("probe sizes: min=%d max=%d  (MIN_N=%d after tiling)",
            min(_sizes), max(_sizes), MIN_N)
logger.info("loaders: %d val / %d test batches per pass (train built below, "
            "after the simulated pool)", len(val_loader), len(test_loader))


# %% ── simulated probes ─────────────────────────────────────────────────────
# The reference recipe trains on ~50% synthetic probes (p_sim=0.5, n_sim=2000),
# and nothing in models_training_point_transformer.py says so — both are
# argparse defaults that the gate at train.py:553 happens to satisfy.
#
# A "simulated probe" contains REAL neurons regrouped along a random line
# through the pooled training cloud: it manufactures insertion trajectories the
# dataset does not contain, which is what teaches the U-Net region sequence from
# more than 561 real tracks.
#
# We subclass SimulatedProbeDataset to inherit _sample_virtual_probe verbatim
# (dataset.py:1155-1246) — the cylinder filter, the per-region density thinning
# and the channel assignment are all reused. Only __init__ is replaced, because
# the reference's builds its pool by looping over NPZ files (dataset.py:1026-1030)
# with no seam for pre-pooled arrays. This is the same pattern
# SimulatedCombinedDataset uses.
#
# _sample_virtual_probe reads exactly five attributes: geom, xyz, labels,
# region_density, r_mm. Everything else below feeds our own __getitem__.
from neuropixel import trace_header
from spike_ephys.pt_segmentation.dataset import SimulatedProbeDataset

_th = trace_header(version=1)
NP1_GEOM = np.c_[_th["x"], _th["y"]].astype(np.float32)   # (384, 2) um


def region_density(split: SplitIndex, default: float = 30.0) -> np.ndarray:
    """Median neurons-per-mm of DV extent, per class, across real probes.

    Converts dataset.py:1089-1097 and :1126-1129. This drives the thinning step
    in _sample_virtual_probe: a cylinder through the pooled cloud would
    otherwise return far more neurons than any real insertion, making synthetic
    probes separable from real ones by neuron count alone.

    Args:
        split: probes to measure (train only — this is a fitted statistic).
        default: density for classes never seen with >=2 neurons on a probe.

    Returns:
        (n_classes,) float32, neurons per mm.
    """
    per_class: dict[int, list[float]] = {c: [] for c in range(n_classes)}
    for pid in split.pids:
        rows = split.pid_to_rows[pid]
        labs, dv = LABELS[rows], BREGMA_XYZ[rows][:, 2]      # DV is axis 2, mm
        for c in np.unique(labs):
            m = labs == c
            if m.sum() < 2:
                continue
            extent = dv[m].max() - dv[m].min()
            if extent > 0.05:
                per_class[int(c)].append(float(m.sum()) / extent)
    out = np.full(n_classes, default, dtype=np.float32)
    for c, vals in per_class.items():
        if vals:
            out[c] = np.median(vals)
    return out


class SimulatedProbes(SimulatedProbeDataset):
    """Virtual insertions through the pooled training neurons.

    Deliberately does NOT call super().__init__ — that reads NPZ files. We set
    the five attributes _sample_virtual_probe needs, plus the row indices and
    target locations our __getitem__ uses, and inherit the sampler.

    Args:
        split: the pool to sample from (train only — pooling val/test would leak).
        n_samples: how many draws __len__ reports.
        rng: jitter source for probe_xyz.
        r_mm: cylinder radius in mm (reference default 0.5).
    """

    def __init__(self, split: SplitIndex, n_samples: int,
                 rng: np.random.Generator, r_mm: float = 0.5):
        self.geom = NP1_GEOM
        self.rows = split.rows
        self.xyz = BREGMA_XYZ[split.rows]                    # bregma mm
        self.labels = LABELS[split.rows]
        self.region_density = region_density(split)
        self.r_mm = r_mm
        self.min_neurons = MIN_N
        self.n_samples = n_samples
        self.rng = rng
        # Per-neuron planned coordinates, in split.rows order. Simulated probes
        # have no pid, so target_loc comes from each neuron's own real probe.
        self.target_locs = np.concatenate(
            [target_xyz(pid, split.pid_to_rows[pid]) for pid in split.pids])

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, _idx: int) -> tuple[torch.Tensor, ...]:
        """One virtual probe. Mirrors dataset.py:1251-1261's retry/fallback."""
        for _ in range(50):
            neuron_idx, assigned_ch = self._sample_virtual_probe()
            if len(neuron_idx) >= self.min_neurons:
                break
        else:
            # Reference falls back to random neurons on random channels — a
            # geometrically meaningless probe that still enters training.
            neuron_idx = np.random.choice(len(self.xyz), self.min_neurons, replace=False)
            assigned_ch = np.random.randint(0, 384, size=self.min_neurons, dtype=np.int32)

        rows = self.rows[neuron_idx]
        wvf, acg, stlfp, stpc = probe_features(rows)
        labels, bregma = self.labels[neuron_idx], self.xyz[neuron_idx]
        soft = bregma_to_soft_labels(bregma, label2idx, ATLAS)
        points = augment_probe_xyz(probe_xyz_from_xy(self.geom[assigned_ch], self.rng))
        # 8 slots only: simulated probes are train-only and never evaluated, so
        # they never need the `rows` traceback slot.
        arrays = (points, wvf, acg, stlfp, stpc, labels, soft,
                  self.target_locs[neuron_idx])
        return tuple(torch.from_numpy(np.ascontiguousarray(a)) for a in arrays)


# %% ── checks ───────────────────────────────────────────────────────────────
_sim = SimulatedProbes(SPLITS["train"], n_samples=2000, rng=np.random.default_rng(SEED))
_idx2label = {v: k for k, v in label2idx.items()}
logger.info("region density (neurons/mm): %s",
            {_idx2label[i]: round(float(d)) for i, d in enumerate(_sim.region_density)})

_ns = []
for _i in range(5):
    _out = _sim[_i]
    assert len(_out) == len(SLOTS)
    assert all(t.shape[0] == _out[0].shape[0] for t in _out)
    _ns.append(_out[0].shape[0])
logger.info("simulated probes: N per draw = %s (real probes: %d-%d)",
            _ns, min(_sizes), max(_sizes))


# %% ── mixing real and simulated ────────────────────────────────────────────
# MixedDataset is reused directly (dataset.py:2155-2175) — it takes any two
# indexable datasets and needs no subclassing.
#
# Two consequences to keep in mind:
#   1. __getitem__ IGNORES idx and draws at random, so shuffle= is irrelevant
#      and sampling is WITH replacement.
#   2. __len__ is N_SIM, so "one epoch" is N_SIM random draws, NOT a pass over
#      the data. With 561 real probes and p_sim=0.5, each real probe is seen
#      ~1.8 times per epoch on average — some four times, some not at all.
#      That also means --epochs is a count of draws/N_SIM, and any cosine LR
#      schedule is pinned to that nominal number rather than to data passes.
from spike_ephys.pt_segmentation.dataset import MixedDataset

if P_SIM > 0 and N_SIM > 0:
    train_dataset = MixedDataset(
        ProbeDataset(SPLITS["train"], augment=True),
        SimulatedProbes(SPLITS["train"], n_samples=N_SIM,
                        rng=np.random.default_rng(SEED), r_mm=SIM_R_MM),
        p_sim=P_SIM, total_samples=N_SIM)
    logger.info("Train: mixing %d real probes with simulated at p_sim=%.2f, "
                "epoch = %d draws", len(SPLITS["train"].pids), P_SIM, N_SIM)
else:
    train_dataset = ProbeDataset(SPLITS["train"], augment=True)
    logger.info("Train: %d real probes, epoch = one pass (P_SIM=0)",
                len(train_dataset))

train_loader = make_loader(train_dataset, shuffle=True)


# %% ── checks ───────────────────────────────────────────────────────────────
assert len(train_loader) == (N_SIM if P_SIM > 0 else len(SPLITS["train"].pids))
_b = next(iter(train_loader))
assert len(_b) == len(SLOTS)
assert all(t.shape[0] == _b[0].shape[0] for t in _b)
logger.info("train batch: N=%d  slots=%d  batches/epoch=%d",
            _b[0].shape[0], len(_b), len(train_loader))

# Draws must differ across workers — same probe every time would mean the
# per-worker RNG seeding silently failed.
_draws = [b[0].shape[0] for _, b in zip(range(8), train_loader)]
logger.info("first 8 draws, N = %s (unique: %d)", _draws, len(set(_draws)))


# %% ── model ─────────────────────────────────────────────────────────────────
# NeuronSegmenter is reused unchanged (model.py:628-1002). Verified: it builds
# and runs a forward pass with our exact shapes, and with exclude_stlfp=True it
# does not even construct stlfp_enc — encoders are wvf_enc, acg_enc, stpc_enc.
#
# The ONE thing that must be overridden is the target-location standardization.
# model.py:377-378 hardcodes constants measured on the 2026_W09 release; the z
# mean is 1.8 mm (1.24 sigma) off for W37, which would centre standardized z at
# +1.41 instead of 0. _standardize_loc reads these as module globals at call
# time (model.py:381-383), so assigning to the module is enough — no subclass.
import spike_ephys.pt_segmentation.model as pt_model
from spike_ephys.pt_segmentation.model import NeuronSegmenter

pt_model.BREGMA_MEAN = torch.tensor(TARGET_MEAN, dtype=torch.float32)
pt_model.BREGMA_STD = torch.tensor(TARGET_STD, dtype=torch.float32)
assert torch.allclose(
    pt_model._standardize_loc(torch.tensor(TARGET_MEAN, dtype=torch.float32)[None]),
    torch.zeros(1, 3), atol=1e-6), "standardization constants did not take"
logger.info("Patched target-loc constants: mean=%s std=%s",
            np.round(TARGET_MEAN, 3), np.round(TARGET_STD, 3))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# run_048_arch / trial_024, from ARCH_HPARAMS in the reference launcher
# (not in this repo). feature_type stays "all" even
# when USE_STLFP is False — that is how the reference expresses "four streams
# available, stLFP dropped", and it is exclude_stlfp that removes the encoder.
MODEL_KWARGS = dict(
    n_classes=n_classes,
    feature_type="all",
    exclude_stlfp=not USE_STLFP,
    feat_dim=32,            # per-stream encoder output width
    share_planes=4,         # attention head sharing in PointTransformerLayer
    nsamples=[8, 16, 16],   # kNN neighbourhood per encoder stage
    planes=[48, 96, 192],   # channel width per stage
    use_target_loc=USE_TARGET_LOC,   # concatenate target_xyz at fusion
    normalize_loc=True,     # ...after _standardize_loc
    mlp_classifier=(MODEL_VARIANT == "mlp"),   # True drops the PT U-Net
)

model = NeuronSegmenter(**MODEL_KWARGS).to(DEVICE)
logger.info("Model: %s [%s], %s params, %d classes, device=%s",
            type(model).__name__, MODEL_VARIANT,
            f"{sum(p.numel() for p in model.parameters()):,}", n_classes, DEVICE)
logger.info("Encoders built: %s",
            [n for n, _ in model.named_children() if n.endswith("_enc")])


# %% ── checks ───────────────────────────────────────────────────────────────
# One real batch end to end. Slot names rather than positions, so USE_STLFP is
# the only switch that decides what the model is fed.
_b = dict(zip(SLOTS, next(iter(val_loader))))
model.eval()
with torch.no_grad():
    _logits, _merfish = model(
        _b["probe_xyz"].to(DEVICE),
        wvf=_b["wvf"].to(DEVICE),
        acg=_b["acg"].to(DEVICE),
        stlfp=_b["stlfp"].to(DEVICE) if USE_STLFP else None,
        stpc=_b["stpc"].to(DEVICE),
        target_loc=_b["target_xyz"].to(DEVICE) if USE_TARGET_LOC else None,
    )
assert _logits.shape == (_b["labels"].shape[0], n_classes), _logits.shape
assert _merfish is None, "merfish head should be absent for this recipe"
logger.info("forward on a real probe: N=%d -> logits%s",
            _logits.shape[0], tuple(_logits.shape))


# %% ── loss and class weights ───────────────────────────────────────────────
# Converts train.py:773-801 (weights) and :209-211 (loss).
#
# Which loss actually runs is easy to get wrong. train.py:871-872 builds a
# WEIGHTED CrossEntropyLoss for train and an UNWEIGHTED one for val, both with
# label_smoothing=0.1 — and for this recipe NEITHER ever runs. The branch at
# train.py:209-213 takes soft_cross_entropy whenever soft_targets is not None,
# which use_soft_labels=True guarantees, so both nn.CrossEntropyLoss objects and
# the label smoothing are dead code.
#
# class_weights lives in the SHARED _epoch_kw (train.py:912-921) handed to both
# run_epoch calls, so train and val use the SAME weighted soft cross-entropy.
# Their losses are therefore directly comparable, and val loss is a fair early-
# stopping signal.
from spike_ephys.pt_segmentation.train import soft_cross_entropy


def inverse_frequency_weights(split: SplitIndex) -> np.ndarray:
    """w_c = total / (n_classes * count_c), from the TRAIN split (train.py:793-794).

    Counted over real probes only — the reference does the same, and counting
    simulated draws would make the weights depend on the augmentation.

    Args:
        split: train split.

    Returns:
        (n_classes,) float32.
    """
    counts = np.bincount(LABELS[split.rows], minlength=n_classes)
    return (counts.sum() / (n_classes * np.maximum(counts, 1))).astype(np.float32)


CLASS_WEIGHTS = torch.from_numpy(inverse_frequency_weights(SPLITS["train"])).to(DEVICE)


def compute_loss(logits: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
    """Class-weighted soft cross-entropy (train.py:67-81, called at :211).

    Each neuron's target is a DISTRIBUTION, so the per-sample weight is the
    expected class weight under that distribution rather than a table lookup:
    ``(soft * class_weights).sum(-1)``. A boundary neuron split between a rare
    and a common region gets a weight in between.

    Args:
        logits: (N, n_classes) raw model output.
        soft: (N, n_classes) target probabilities, rows summing to 1.

    Returns:
        Scalar loss.
    """
    return soft_cross_entropy(logits, soft, CLASS_WEIGHTS)


# %% ── checks ───────────────────────────────────────────────────────────────
_idx2label = {v: k for k, v in label2idx.items()}
logger.info("class weights: %s",
            {_idx2label[i]: round(float(w), 2) for i, w in enumerate(CLASS_WEIGHTS.cpu())})
logger.info("  weight ratio max/min = %.1fx (%s vs %s)",
            CLASS_WEIGHTS.max().item() / CLASS_WEIGHTS.min().item(),
            _idx2label[int(CLASS_WEIGHTS.argmax())], _idx2label[int(CLASS_WEIGHTS.argmin())])

_loss = compute_loss(_logits, _b["soft"].to(DEVICE))
assert _loss.ndim == 0 and torch.isfinite(_loss)
# An untrained model should sit near ln(n_classes) before weighting skews it.
logger.info("loss on one untrained batch: %.4f  (ln(%d) = %.4f)",
            _loss.item(), n_classes, float(np.log(n_classes)))


# %% ── epoch loop and metrics ───────────────────────────────────────────────
# run_epoch is reused WHOLESALE (train.py:111-297). Our 8-slot tuple is byte-for
# -byte the layout its feature_type="all" branch expects:
#
#   (p, wvf, acg, stlfp, stpc, labels, soft, bregma)   train.py:140, :147-149
#
# so the positional unpacking lands correctly, and we inherit the loss call, the
# gradient clipping, and all six metrics for free. Passing stlfp is harmless when
# USE_STLFP is False: the model has no stlfp_enc and simply ignores the argument
# (model.py:790-796).
#
# The DDP all_reduce inside it is skipped because dist.is_initialized() is False.
#
# Metrics returned: loss, acc, miou, miou_no_root, macro_f1, macro_f1_no_root.
# The _no_root variants mask ONLY the root class (train.py:277-285), so
# void/void_fluid still count in their macro average — macro_f1_excluding below
# is what drops them from the selection metric under CLASS_MODE="mask_metric".
import torch.nn as nn

from spike_ephys.pt_segmentation.train import intersection_and_union, run_epoch

ROOT_IDX = label2idx.get("root")

# criterion is required positionally but never reached: the soft-label branch at
# train.py:209-211 always wins while use_soft_labels is True. Passed as a real
# object rather than None so an upstream change fails loudly instead of at None.
CRITERION = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS, label_smoothing=0.1)

EPOCH_KWARGS = dict(
    use_soft_labels=True,
    class_weights=CLASS_WEIGHTS,   # shared by train AND val — losses comparable
    use_target_loc=USE_TARGET_LOC,
    n_merfish=0,                   # no auxiliary head
    feature_type="all",
    use_channel_features=False,
    root_idx=ROOT_IDX,
)


def macro_f1_excluding(loader: DataLoader, exclude: tuple[str, ...]) -> float:
    """Macro-F1 over the classes NOT named in ``exclude``.

    run_epoch's macro_f1_no_root masks a single index (train.py:277-285), so it
    cannot exclude void/void_fluid as well. This computes the same quantity over
    an arbitrary exclusion set, reusing intersection_and_union so the arithmetic
    stays identical to the reference's.

    Also used as the COMMON comparison metric across CLASS_MODEs: scoring every
    mode on the same 10 real regions is what makes their numbers comparable.

    Args:
        loader: 8-slot loader, shuffle=False.
        exclude: class acronyms to leave out of the average.

    Returns:
        Macro-F1 over the remaining classes that have support.
    """
    inter, pred_n, tgt_n = (np.zeros(n_classes) for _ in range(3))
    model.eval()
    with torch.no_grad():
        for batch in loader:
            b = dict(zip(SLOTS, batch))
            if b["probe_xyz"].shape[0] < 4:
                continue
            logits, _ = model(
                b["probe_xyz"].to(DEVICE), wvf=b["wvf"].to(DEVICE),
                acg=b["acg"].to(DEVICE),
                stlfp=b["stlfp"].to(DEVICE) if USE_STLFP else None,
                stpc=b["stpc"].to(DEVICE),
                target_loc=b["target_xyz"].to(DEVICE) if USE_TARGET_LOC else None)
            pred, true = logits.argmax(-1).cpu().numpy(), b["labels"].numpy()
            i_, _, t_ = intersection_and_union(pred, true, n_classes)
            inter += i_
            tgt_n += t_
            pred_n += np.histogram(pred, bins=np.arange(n_classes + 1))[0]

    precision = inter / (pred_n + 1e-8)
    recall = inter / (tgt_n + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    keep = tgt_n > 0
    for name in exclude:
        if name in label2idx:
            keep[label2idx[name]] = False
    return float(f1[keep].mean()) if keep.any() else 0.0


def run_one_epoch(loader: DataLoader, optimiser=None) -> dict:
    """One pass over ``loader``; train when an optimiser is given, else evaluate.

    Args:
        loader: train, val or test loader.
        optimiser: the optimiser for training, or None to evaluate under
            no_grad. This single argument is what switches run_epoch between
            model.train() and model.eval().

    Returns:
        dict with loss, acc, miou, miou_no_root, macro_f1, macro_f1_no_root.
    """
    return run_epoch(model, loader, CRITERION, optimiser, DEVICE, n_classes, 0,
                     **EPOCH_KWARGS)


# %% ── checks ───────────────────────────────────────────────────────────────
# Evaluate on a handful of val probes — a full pass is 119 batches and this is
# only confirming the plumbing.
_mini = SplitIndex(
    name="mini", pids=SPLITS["val"].pids[:5],
    rows=np.concatenate([SPLITS["val"].pid_to_rows[p] for p in SPLITS["val"].pids[:5]]),
    pid_to_rows={p: SPLITS["val"].pid_to_rows[p] for p in SPLITS["val"].pids[:5]})
_metrics = run_one_epoch(make_loader(ProbeDataset(_mini, augment=False), shuffle=False))
logger.info("untrained metrics on 5 val probes: %s",
            {k: round(v, 4) for k, v in _metrics.items()})
logger.info("  chance accuracy would be ~%.3f (1/%d)", 1 / n_classes, n_classes)
assert set(_metrics) == {"loss", "acc", "miou", "miou_no_root",
                         "macro_f1", "macro_f1_no_root"}


# %% ── training loop ────────────────────────────────────────────────────────
# Converts train.py:871-877 (optimiser) and :900-1026 (loop). Written out rather
# than reused: the reference's loop is inline in main() and interleaved with DDP
# broadcasts, rank guards, Optuna pruning and resume handling, none of which
# apply here.
#
# Hyperparameters are ARCH_HPARAMS (run_048_arch / trial_024). The odd lr/wd
# values are sweep results, not hand-tuned.
import csv

EPOCHS = int(os.environ.get("PT_EPOCHS", 80))
LR = 6.334e-4
WD = 8.442e-4
PATIENCE = 15
METRIC = "macro_f1_no_root"   # drives BOTH checkpoint selection and early stop


def train(n_epochs: int, loaders: tuple[DataLoader, DataLoader],
          out_dir: Path, tag: str = "") -> dict:
    """Train, selecting the best checkpoint on ``METRIC``.

    Note what one "epoch" means here: with P_SIM > 0 the train loader is a
    MixedDataset of N_SIM random draws, NOT a pass over the data. CosineAnnealingLR
    is pinned to ``n_epochs``, so changing it changes the LR schedule shape too.

    Args:
        n_epochs: cosine schedule length and the cap on epochs run.
        loaders: (train_loader, val_loader).
        out_dir: destination for checkpoints and train_log.csv.
        tag: suffix for the checkpoint filenames, for smoke runs.

    Returns:
        {"best_metric", "best_epoch", "epochs_run"}.
    """
    train_loader_, val_loader_ = loaders
    out_dir.mkdir(parents=True, exist_ok=True)

    optimiser = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=n_epochs)

    best_metric, best_epoch, no_improve = -float("inf"), -1, 0
    log_path = out_dir / f"train_log{tag}.csv"
    with open(log_path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["epoch", "train_loss", "train_acc", "train_f1nr",
                         "val_loss", "val_acc", "val_miou", "val_f1nr", "lr"])

        for epoch in range(n_epochs):
            tr = run_one_epoch(train_loader_, optimiser)
            va = run_one_epoch(val_loader_)
            scheduler.step()
            lr_now = scheduler.get_last_lr()[0]

            # Selection metric. In "mask_metric" mode run_epoch's single-index
            # mask cannot exclude void/void_fluid too, so recompute over the full
            # exclusion set. The extra val pass costs ~1 s.
            if CLASS_MODE == "mask_metric":
                va[METRIC] = macro_f1_excluding(val_loader_, METRIC_EXCLUDE)

            writer.writerow([epoch + 1,
                             f"{tr['loss']:.6f}", f"{tr['acc']:.6f}", f"{tr['macro_f1_no_root']:.6f}",
                             f"{va['loss']:.6f}", f"{va['acc']:.6f}", f"{va['miou']:.6f}",
                             f"{va['macro_f1_no_root']:.6f}", f"{lr_now:.3e}"])
            fh.flush()
            logger.info("[%03d/%d] train loss=%.4f acc=%.4f | val loss=%.4f acc=%.4f "
                        "mIoU=%.4f F1nr=%.4f | lr=%.2e",
                        epoch + 1, n_epochs, tr["loss"], tr["acc"], va["loss"],
                        va["acc"], va["miou"], va[METRIC], lr_now)

            ckpt = {"epoch": epoch, "model": model.state_dict(),
                    "optimiser": optimiser.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_metric": best_metric, "metric_name": METRIC,
                    "label2idx": label2idx, "model_kwargs": MODEL_KWARGS,
                    "target_mean": TARGET_MEAN, "target_std": TARGET_STD}
            # Atomic save: torch.save's zip writer can be caught mid-write by a
            # reader, and a truncated checkpoint is worse than no checkpoint.
            save_checkpoint(ckpt, out_dir / f"last_model{tag}.pth")

            if va[METRIC] > best_metric:
                best_metric, best_epoch, no_improve = va[METRIC], epoch, 0
                ckpt["best_metric"] = best_metric
                save_checkpoint(ckpt, out_dir / f"best_model{tag}.pth")
                logger.info("  new best %s = %.4f", METRIC, best_metric)
            else:
                no_improve += 1
                if PATIENCE > 0 and no_improve >= PATIENCE:
                    logger.info("  early stop: no gain on %s for %d epochs",
                                METRIC, PATIENCE)
                    break

    return {"best_metric": best_metric, "best_epoch": best_epoch + 1,
            "epochs_run": epoch + 1}


def save_checkpoint(state: dict, path: Path) -> None:
    """Write via a temp file and rename, so a reader never sees a partial file."""
    tmp = path.with_suffix(".pth.tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


# %% ── checks ───────────────────────────────────────────────────────────────
# Two epochs on 5 train / 5 val probes — enough to prove the loop, the schedule,
# the CSV and both checkpoints work. The real run uses EPOCHS with train_loader.
_mini_tr = SplitIndex(
    name="mini_tr", pids=SPLITS["train"].pids[:5],
    rows=np.concatenate([SPLITS["train"].pid_to_rows[p] for p in SPLITS["train"].pids[:5]]),
    pid_to_rows={p: SPLITS["train"].pid_to_rows[p] for p in SPLITS["train"].pids[:5]})
_smoke = train(2,
               (make_loader(ProbeDataset(_mini_tr, augment=True), shuffle=True),
                make_loader(ProbeDataset(_mini, augment=False), shuffle=False)),
               SAVE_DIR, tag="_smoke")
logger.info("smoke run: %s", _smoke)
for _f in ("best_model_smoke.pth", "last_model_smoke.pth", "train_log_smoke.csv"):
    assert (SAVE_DIR / _f).exists(), _f
_ck = torch.load(SAVE_DIR / "best_model_smoke.pth", map_location="cpu", weights_only=False)
assert _ck["label2idx"] == label2idx and _ck["metric_name"] == METRIC
logger.info("checkpoint carries label2idx (%d classes), model_kwargs and "
            "target-loc constants", len(_ck["label2idx"]))


# %% ── test-set evaluation ──────────────────────────────────────────────────
# Converts train.py:1028-1245. Runs ONCE, on the best checkpoint, after training
# is finished — test never influences early stopping or model selection.
#
# Two passes over the test loader, as the reference does: run_epoch for the
# headline metrics, then a second pass collecting per-neuron predictions.
#
# NOTE on a reference naming trap: train.py:1175 saves `bregma` into
# test_predictions.npz under the key "xyz", but `bregma` there is batch[-1]
# (train.py:1129) — the PLANNED target location, not the neuron's true
# coordinates. Anyone plotting that file's "xyz" as anatomy is plotting the
# trajectory. We save it as "target_xyz" instead.
import json


def evaluate_test(ckpt_path: Path, split: SplitIndex,
                  out_dir: Path, tag: str = "") -> dict:
    """Score the best checkpoint on a split and write the artefacts.

    Builds two loaders over the same probes: an 8-slot one for run_one_epoch
    (run_epoch's layout is fixed) and a 9-slot one carrying `rows`, so every
    prediction can be traced back to a good-row and its true coordinates.

    Args:
        ckpt_path: checkpoint to load (normally best_model.pth).
        split: the split to score; probe order comes from split.pids.
        out_dir: destination for test_metrics.json / test_predictions.npz.
        tag: filename suffix, for smoke runs.

    Returns:
        The overall metrics dict.
    """
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt["model"])
    logger.info("Loaded %s (epoch %d, %s=%.4f)", ckpt_path.name,
                ckpt["epoch"] + 1, ckpt["metric_name"], ckpt["best_metric"])

    pids = split.pids
    overall = run_one_epoch(
        make_loader(ProbeDataset(split, augment=False), shuffle=False))
    loader = make_loader(
        ProbeDataset(split, augment=False, return_rows=True), shuffle=False)

    inter, union, pred_n, tgt_n = (np.zeros(n_classes) for _ in range(4))
    all_pids, all_target, all_true, all_pred, all_probs = [], [], [], [], []
    all_rows = []

    model.eval()
    with torch.no_grad():
        for probe_i, batch in enumerate(loader):
            b = dict(zip(EVAL_SLOTS, batch))
            if b["probe_xyz"].shape[0] < 4:      # skipped by run_epoch too
                continue
            logits, _ = model(
                b["probe_xyz"].to(DEVICE), wvf=b["wvf"].to(DEVICE),
                acg=b["acg"].to(DEVICE),
                stlfp=b["stlfp"].to(DEVICE) if USE_STLFP else None,
                stpc=b["stpc"].to(DEVICE),
                target_loc=b["target_xyz"].to(DEVICE) if USE_TARGET_LOC else None)
            pred = logits.argmax(-1).cpu().numpy()
            true = b["labels"].numpy()

            i_, u_, t_ = intersection_and_union(pred, true, n_classes)
            inter += i_
            union += u_
            tgt_n += t_
            pred_n += np.histogram(pred, bins=np.arange(n_classes + 1))[0]

            all_pids.extend([pids[probe_i]] * len(pred))
            all_target.append(b["target_xyz"].numpy())
            all_rows.append(b["rows"].numpy())
            all_true.append(true)
            all_pred.append(pred)
            all_probs.append(torch.softmax(logits, -1).cpu().numpy())

    iou = inter / (union + 1e-8)
    precision = inter / (pred_n + 1e-8)
    recall = inter / (tgt_n + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)

    idx2label = {v: k for k, v in label2idx.items()}
    per_class = {idx2label[i]: {"iou": float(iou[i]), "f1": float(f1[i]),
                                "precision": float(precision[i]),
                                "recall": float(recall[i]),
                                "support": int(tgt_n[i])}
                 for i in range(n_classes)}

    (out_dir / f"test_metrics{tag}.json").write_text(json.dumps(
        {"overall": overall, "per_class": per_class,
         "best_epoch": ckpt["epoch"] + 1, "metric_name": ckpt["metric_name"]},
        indent=2))
    rows_cat = np.concatenate(all_rows)
    np.savez_compressed(
        out_dir / f"test_predictions{tag}.npz",
        pids=np.array(all_pids),
        rows=rows_cat,                            # good-row index per neuron
        bregma_xyz=BREGMA_XYZ[rows_cat],          # TRUE CCF coords, mm
        target_xyz=np.concatenate(all_target),    # PLANNED coords — see note above
        true_labels=np.concatenate(all_true),
        pred_labels=np.concatenate(all_pred),
        probs=np.concatenate(all_probs),
        class_names=np.array([idx2label[i] for i in range(n_classes)]))

    # Probes under MIN_N are padded by repeating neurons, so some rows appear
    # more than once and inflate per-class support. `rows` is what lets a
    # consumer find them: np.unique(rows, return_index=True).
    n_dup = len(rows_cat) - len(np.unique(rows_cat))
    if n_dup:
        logger.info("%d of %d saved neurons are tiling duplicates (%.1f%%) — "
                    "deduplicate on `rows` before treating support as real",
                    n_dup, len(rows_cat), 100 * n_dup / len(rows_cat))

    logger.info("%-11s %8s %8s %8s %8s %10s", "Region", "IoU", "F1", "Prec", "Rec", "Support")
    for i in range(n_classes):
        if tgt_n[i] > 0:
            logger.info("%-11s %8.4f %8.4f %8.4f %8.4f %10d", idx2label[i],
                        iou[i], f1[i], precision[i], recall[i], int(tgt_n[i]))
    return overall


# %% ── checks ───────────────────────────────────────────────────────────────
# Scores the 2-epoch smoke checkpoint on 5 test probes: the numbers are
# meaningless, the plumbing is what is under test.
_mini_te = SplitIndex(
    name="mini_te", pids=SPLITS["test"].pids[:5],
    rows=np.concatenate([SPLITS["test"].pid_to_rows[p] for p in SPLITS["test"].pids[:5]]),
    pid_to_rows={p: SPLITS["test"].pid_to_rows[p] for p in SPLITS["test"].pids[:5]})
_te = evaluate_test(SAVE_DIR / "best_model_smoke.pth", _mini_te, SAVE_DIR, tag="_smoke")
_npz = np.load(SAVE_DIR / "test_predictions_smoke.npz", allow_pickle=True)
assert len(_npz["pids"]) == len(_npz["true_labels"]) == len(_npz["probs"])
assert _npz["probs"].shape[1] == n_classes
assert set(_npz["pids"].tolist()) <= set(_mini_te.pids)
# bregma_xyz must be the TRUE coordinates, not a copy of the planned ones.
assert _npz["bregma_xyz"].shape == _npz["target_xyz"].shape
assert not np.allclose(_npz["bregma_xyz"], _npz["target_xyz"])
assert np.array_equal(_npz["bregma_xyz"], BREGMA_XYZ[_npz["rows"]])
logger.info("test_predictions_smoke.npz: %d neurons, keys=%s",
            len(_npz["pids"]), sorted(_npz.files))
logger.info("  mean |true - planned| per axis (mm): %s",
            np.round(np.abs(_npz["bregma_xyz"] - _npz["target_xyz"]).mean(0), 3))


# %% ── the real run ─────────────────────────────────────────────────────────
# Everything above is setup plus cheap smoke tests, so the script can be run top
# to bottom (or cell by cell) without starting an 80-epoch job. Flip
# RUN_TRAINING, or just execute this cell interactively, to launch for real.
#
# Equivalent to:
#   the reference launcher around spike_ephys.pt_segmentation.train.main(),
#       with --npz_dir ... --cell_agg_dir ... --channels_pqt ... \
#       --split_dir ... --out_dir ... --seed 42
# except that the NPZ directory is not needed, labels come from coordinates via
# ClassifierAtlas (13 classes, including void_fluid), and the target-location
# standardization constants are measured on W37 rather than the stale W09 ones.
RUN_TRAINING = os.environ.get("PT_RUN_TRAINING", "") == "1"

if RUN_TRAINING:
    # Rebuild the model: the smoke test above trained the module-level `model`
    # for 2 epochs, and train()/evaluate_test() both act on that global. Starting
    # a real run without this would resume from smoke-test weights.
    model = NeuronSegmenter(**MODEL_KWARGS).to(DEVICE)
    torch.manual_seed(SEED)
    logger.info("Starting: %d epochs x %s, %d train / %d val / %d test probes",
                EPOCHS,
                f"{N_SIM} draws (p_sim={P_SIM})" if P_SIM > 0 else "one pass",
                len(SPLITS["train"].pids), len(SPLITS["val"].pids),
                len(SPLITS["test"].pids))

    _t0 = time.time()
    summary = train(EPOCHS, (train_loader, val_loader), SAVE_DIR)
    logger.info("Training done in %.1f min: best %s=%.4f at epoch %d of %d run",
                (time.time() - _t0) / 60, METRIC, summary["best_metric"],
                summary["best_epoch"], summary["epochs_run"])

    # Test is scored ONCE, on the best checkpoint, after training has finished —
    # it never influenced early stopping or model selection.
    test_metrics = evaluate_test(SAVE_DIR / "best_model.pth", SPLITS["test"], SAVE_DIR)
    logger.info("TEST: acc=%.4f mIoU=%.4f macro_f1=%.4f %s=%.4f",
                test_metrics["acc"], test_metrics["miou"],
                test_metrics["macro_f1"], METRIC, test_metrics[METRIC])
    logger.info("Artefacts in %s: best_model.pth, last_model.pth, train_log.csv, "
                "test_metrics.json, test_predictions.npz", SAVE_DIR)
else:
    logger.info("RUN_TRAINING=False — setup and smoke tests only. "
                "Set it True (or run this cell) to launch %d epochs.", EPOCHS)

# %%

