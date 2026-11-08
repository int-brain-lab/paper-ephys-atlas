"""Model access for the paper-figure scripts: every model is loaded from the Hugging Face Hub.

The figures were written against a local release registry. These helpers return the same objects
the figure bodies consume, sourced through :func:`ephysatlas.load_pretrained` -- so re-running a
figure against a newly published model reproduces it with updated numbers, and nothing is read
from a hand-staged local directory.

Model access and file locations, and one piece of style shared by every figure: the Cosmos colors
(:data:`COSMOS_COLORS`), set on every ``BrainRegions`` as soon as this module is imported.
"""

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR
from iblatlas.regions import BrainRegions

logger = logging.getLogger(__name__)

# The Cosmos colors of the paper: the Allen colors, hand-tuned to be calmer and easier to tell apart.
COSMOS_COLORS = {
    "TH": "#E37A89",
    "MB": "#C579BE",
    "HPF": "#93C35E",
    "CNU": "#88C3E7",
    "CTXsp": "#A4DAB1",
    "HB": "#F6A88D",
    "Isocortex": "#67BB75",
    "HY": "#C65A4F",
    "OLF": "#93CFC1",
    "CB": "#D7B528",  # darkened from #E5DF90 (2026-11-01): it was lost against the gray brain
}


def apply_cosmos_colors(regions) -> None:
    """Set the Cosmos rows of ``regions.rgb`` (both hemispheres) to :data:`COSMOS_COLORS`."""
    acronym = np.asarray(regions.acronym, dtype=object)
    for name, color in COSMOS_COLORS.items():
        regions.rgb[acronym == name] = [int(color[i : i + 2], 16) for i in (1, 3, 5)]


def _use_cosmos_colors() -> None:
    """Every ``BrainRegions`` (and so every ``AllenAtlas``) made from now on has the paper's colors,
    so the many figures that read ``regions.rgb`` need no change."""
    original = BrainRegions.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        apply_cosmos_colors(self)

    BrainRegions.__init__ = init


_use_cosmos_colors()

# The published interpolation models, and the vintage the figures are made from.
CHANNEL_MODEL_HUB_REPO_ID = "int-brain-lab/ea-encoder-channel"
UNIT_MODEL_REPO_ID = "int-brain-lab/ea-encoder-unit"
VINTAGE = "2026_W42"  # the feature release
# The channel-level release (Hub tag), trained on VINTAGE's insertions that pass the QC filter
# (scripts/make_release_split.py). Its local release directory, written by
# ``scripts/run_channel_model.py --mode train --no-upload``, is used when present, so the figures
# can be made before the release is published on the Hub.
CHANNEL_MODEL_TAG = "0.0.1"  # model versions are semantic (0.0.1, ...), unlike the year_Www data releases
CHANNEL_MODEL_LOCAL_RELEASE = RESULTS_DIR.joinpath("releases", "ea-encoder-channel", f"{CHANNEL_MODEL_TAG}_encoder")
CHANNEL_MODEL_REPO_ID = (
    str(CHANNEL_MODEL_LOCAL_RELEASE) if CHANNEL_MODEL_LOCAL_RELEASE.is_dir() else CHANNEL_MODEL_HUB_REPO_ID
)
# The unit-level release, trained on the units of UNIT_DATA_VINTAGE (the cells aggregates; their
# positions are those of VINTAGE) that pass the QC filter, with the channel release's context
# volumes and split. Its local release directory, written by
# ``scripts/run_unit_model.py --mode train --no-upload``, is used when present, as for the
# channel model.
UNIT_DATA_VINTAGE = "2026_W41"
UNIT_MODEL_REVISION = "0.0.1"
UNIT_MODEL_LOCAL_RELEASE = RESULTS_DIR.joinpath("releases", "ea-encoder-unit", f"{UNIT_MODEL_REVISION}_unit")
UNIT_MODEL = str(UNIT_MODEL_LOCAL_RELEASE) if UNIT_MODEL_LOCAL_RELEASE.is_dir() else UNIT_MODEL_REPO_ID
# The release's prepared unit data (one directory per release, as scripts/run_unit_model.py).
UNIT_PREPARED_DATA_DIR = DATA_DIR.joinpath("unit_level_model_data", f"prepared_data_{UNIT_MODEL_REVISION}")

# The insertions each release left out, written by scripts/make_release_split.py.
RELEASE_SPLITS = {
    "channel": RESULTS_DIR.joinpath("releases", "splits", f"split_{CHANNEL_MODEL_TAG}.json"),
    "unit": RESULTS_DIR.joinpath("releases", "splits", f"split_{UNIT_MODEL_REVISION}_unit.json"),
}


def release_excluded_pids(model: str = "channel") -> list:
    """The insertions the ``"channel"`` or ``"unit"`` release was trained and scored without, as its
    split recorded them. The figures of a release use this list rather than the current QC filter, so
    they keep showing that release's models and insertions when the filter changes."""
    return json.loads(RELEASE_SPLITS[model].read_text())["excluded_pids"]


# Downloads (feature tables, unit data) go to data_dir; figures and diagnostics to figures_dir.
data_dir = DATA_DIR
figures_dir = RESULTS_DIR.joinpath("figures")
figures_dir.mkdir(parents=True, exist_ok=True)
# Outputs of scripts/interpolation_evaluation (held-out scores with intervals, smoothing widths,
# ceiling, sampling density, five-fold cross-validation), read by channel_interpolation.py and interpolation_accuracy.py.
interpolation_evaluation_dir = RESULTS_DIR.joinpath("interpolation_evaluation", CHANNEL_MODEL_TAG)


def _held_out_pids(split):
    """The set of held-out (test) insertion pids from a split, or None if it has no single one.

    A single train/val/test split exposes ``test_pids`` directly. A k-fold split has no single
    held-out set (every pid is test in exactly one fold), so its identity is its ``split_sha256``
    instead, and this returns None.
    """
    if not split:
        return None
    if split.get("test_pids") is not None:
        return frozenset(str(p) for p in split["test_pids"])
    if split.get("test") is not None:
        return frozenset(str(p) for p in split["test"])
    return None


def check_split_agreement(splits, names=None, on_mismatch="raise"):
    """Verify that models combined in one figure used the same data split.

    Per-model ``split.json`` makes each repo self-contained, but it turns "these models held out
    the same insertions" from a structural guarantee into a convention. A cross-model figure
    (plotting one model's metric beside another's) is only valid, and leak-free, if they agree.
    This checks it before plotting.

    Rules:
      - Models sharing ``split_sha256`` are identical -> pass.
      - Otherwise their held-out (test) insertion sets must match -> pass; if they differ it is a
        real mismatch -> raise (or warn).
      - A model shipping no split, or only k-fold splits whose digests differ (no single held-out
        set to compare), cannot be verified -> warn and pass. A *detectable* mismatch is never
        passed silently.

    Args:
        splits: iterable of split dicts (from ``model_packaging.read_split`` or ``release.split``);
            None entries are allowed (a model that ships no split).
        names: optional labels, for readable messages.
        on_mismatch: ``"raise"`` (default) or ``"warn"``.

    Returns:
        bool: True when agreement is confirmed or there is nothing to compare; False on a detected
        mismatch when ``on_mismatch="warn"``.

    Raises:
        ValueError: On a detected mismatch when ``on_mismatch="raise"``.
    """
    splits = list(splits)
    names = list(names) if names else [f"model{i}" for i in range(len(splits))]
    present = [(n, s) for n, s in zip(names, splits) if s]
    missing = [n for n, s in zip(names, splits) if not s]
    if missing:
        logger.warning(f"cannot verify split agreement: no split.json for {missing}")
    if len(present) < 2:
        return True

    # Fast path: identical canonical digests => same split by construction.
    digests = [s.get("split_sha256") for _, s in present]
    if all(d is not None for d in digests) and len(set(digests)) == 1:
        return True

    # Otherwise compare the held-out insertion sets.
    held = {n: _held_out_pids(s) for n, s in present}
    comparable = {n: h for n, h in held.items() if h is not None}
    if len(comparable) < 2:
        logger.warning(
            "cannot verify split agreement: fewer than two models expose a held-out set "
            f"(digests differ; regime may be k-fold). models={list(held)}"
        )
        return True
    if len(set(comparable.values())) == 1:
        return True

    sizes = {n: len(h) for n, h in comparable.items()}
    message = (
        "models were evaluated on DIFFERENT held-out insertions -- combining them in one figure "
        f"is not comparable and may leak. held-out set sizes: {sizes}"
    )
    if on_mismatch == "raise":
        raise ValueError(message)
    logger.warning(message)
    return False


def legacy_channel_config(wrapper) -> dict:
    """The released channel model's settings, in the layout of the original release ``config.json``.

    The figures read ``config["context"]``, ``config["channel_level"]["neighbors"]`` and
    ``config["data"]``; the published manifest records the same values under its ``config`` block.
    """
    config = wrapper.config or {}
    context = config.get("context") or {}
    neighbourhood = config.get("neighbourhood") or {}
    data = config.get("data") or {}
    return {
        "data": {
            "project": data.get("project", "ea_active"),
            "agg": data.get("agg", "agg_full"),
            "vintage": wrapper.index.get("vintage"),
        },
        "context": {
            "n_cell_pcs": int(context.get("n_cell_pcs", 50)),
            "n_gene_pcs": int(context.get("n_gene_pcs", 50)),
        },
        "channel_level": {
            "neighbors": {
                "radius_um": int(neighbourhood.get("radius_um", 500)),
                "m_max": int(neighbourhood.get("m_max", 8)),
            },
            "architecture": dict(config.get("architecture") or {}),
            "preprocessing": dict(config.get("preprocessing") or {}),
        },
    }


def channel_release(repo_id=CHANNEL_MODEL_REPO_ID, vintage=CHANNEL_MODEL_TAG, *, device="cpu"):
    """Everything the channel-level figures read off a released model.

    Args:
        repo_id (str): Hub repo id, or a local release directory.
        vintage (str): Hub tag to pin.
        device: torch device the models are moved to.

    Returns:
        SimpleNamespace: ``dir`` (local model directory), ``context_dir`` (where the context volumes
        live), ``features`` (ordered predicted features), ``config`` (settings, original layout),
        ``split`` (``train_pids``/``validation_pids``/``test_pids``), ``stats`` (training-data
        statistics incl. clipping thresholds), ``model`` (the torch encoder, eval mode),
        ``conf_model`` (the probe-confidence model, or None), ``wrapper`` (the
        :class:`SpatialEncoder`) and ``predict`` (its ``predict`` method).
    """
    from ephysatlas import load_pretrained

    wrapper = load_pretrained(repo_id, revision=vintage, device=str(device))
    try:
        conf_model = wrapper.load_confidence_model()
    except ValueError as err:
        # Releases published before the architecture was recorded; only the alignment figures
        # need this model, and they refuse to run without it.
        logger.warning(f"confidence model unavailable: {err}")
        conf_model = None
    release = SimpleNamespace(
        dir=wrapper.path_model,
        context_dir=wrapper.context_dir,
        features=wrapper.features,
        config=legacy_channel_config(wrapper),
        split=wrapper.split(),
        stats=wrapper.preprocessing_stats(),
        model=wrapper.model.to(device).eval(),
        conf_model=None if conf_model is None else conf_model.to(device).eval(),
        wrapper=wrapper,
        predict=wrapper.predict,
    )
    logger.info(f"channel model {repo_id}@{vintage}: {len(release.features)} features, dir {release.dir}")
    return release


def unit_release(repo_id=UNIT_MODEL, revision=UNIT_MODEL_REVISION, *, prepared_data_dir=None, device=None):
    """The released unit-level model together with its unit dataset, for the unit-level figures.

    The model comes from the Hugging Face Hub (``repo_id`` at tag ``revision``). The recorded unit
    data are not published with it: they are prepared from the IBL cells aggregates (downloaded
    under ``data_dir`` on first use, needs ONE credentials) with the release's own context volumes
    and probe split, and cached in ``prepared_data_dir``, which is re-prepared automatically if it
    was made for another vintage.

    ``repo_id`` may also be a local release directory (for example one written by
    ``scripts/run_unit_model.py --mode train --no-upload``), to check the figures before publishing.

    Returns:
        UnitModelBundle: model stages, ``data``, joint latents and standardized latents.
    """
    from ephysatlas.unit_level_encoder import Config, load_unit_model

    cfg = Config(
        vintage=UNIT_DATA_VINTAGE,
        data_dir=Path(data_dir),
        # One prepared-data directory per release (as scripts/run_unit_model.py): the cached arrays
        # do not record which insertions were left out.
        prepared_data_dir=Path(
            prepared_data_dir
            or Path(data_dir).joinpath("unit_level_model_data", f"prepared_data_{revision}")
        ).expanduser(),
        output_dir=Path(figures_dir).joinpath("unit_level_model_results"),
    )
    if device is not None:
        cfg.device = str(device)
    if Path(str(repo_id)).is_dir():
        bundle = load_unit_model(cfg, source="release", release_dir=repo_id)
    else:
        bundle = load_unit_model(cfg, source="hub", repo_id=repo_id, revision=revision)
    logger.info(f"unit model {repo_id}@{revision}: {len(bundle.data.pids):,} units, dir {bundle.model_root}")
    return bundle


def check_features(release_features, expected) -> None:
    """Fail loudly if a figure's feature list differs from the released model's output order."""
    if list(release_features) != list(expected):
        missing = sorted(set(expected) - set(release_features))
        extra = sorted(set(release_features) - set(expected))
        raise RuntimeError(
            "released feature order does not match FEATURE_LIST "
            f"(missing from release: {missing}; not in FEATURE_LIST: {extra}). Update ibleatools "
            "or load the release made with this feature list."
        )


_HISTOLOGY_TRACES = None


def reconstructed_track(pid, brain_atlas):
    """The histology trace the auto-alignment figures search along, for one insertion.

    This is the reconstructed probe track as an experimenter has it before the manual alignment:
    the IBL histology track through the insertion's registered track points (Alyx ``xyz_picks``),
    as the alignment GUI has it (ibllib ``EphysAlignment.xyz_samples``: from the top of the atlas
    to 200 µm below the brain, every 10 µm), top to bottom
    (``ephysatlas.alignment.data.HistologyTraces``; cached under ``data_dir``, ONE credentials for
    insertions not cached yet). The manually aligned channel positions are only the reference the
    alignment is scored against: a trace built from them would already encode the alignment.

    Returns:
        np.ndarray: ``[N, 3]`` trace (m), top first.
    """
    global _HISTOLOGY_TRACES
    if _HISTOLOGY_TRACES is None:
        from ephysatlas.alignment.data import HistologyTraces

        _HISTOLOGY_TRACES = HistologyTraces()
    trace = _HISTOLOGY_TRACES.trace(str(pid), brain_atlas)
    if trace is None:
        raise RuntimeError(f"insertion {pid} has no reconstructed histology track (xyz_picks)")
    return np.asarray(trace, dtype=np.float32)


# -- pure atlas helpers, shared by the unit-level figures -----------------------------------------


def cosmos_ids_for_xyz(brain_atlas, xyz_m):
    return np.asarray(brain_atlas.get_labels(np.asarray(xyz_m), mapping="Cosmos"), dtype=np.int64)


def region_color(brain_atlas, acronym: str):
    hit = np.flatnonzero(np.asarray(brain_atlas.regions.acronym, dtype=object) == acronym)
    if len(hit) == 0:
        raise RuntimeError(f"Atlas acronym not found: {acronym}")
    rgb = np.asarray(brain_atlas.regions.rgb[hit[0]], dtype=float)
    return rgb / 255.0 if rgb.max() > 1 else rgb


def region_id(brain_atlas, acronym: str) -> int:
    hit = np.flatnonzero(np.asarray(brain_atlas.regions.acronym, dtype=object) == acronym)
    if len(hit) == 0:
        raise RuntimeError(f"Atlas acronym not found: {acronym}")
    return int(brain_atlas.regions.id[hit[0]])


def figure_path(name) -> Path:
    """Where a figure (or a figure's side output) named ``name`` is written: under figures_dir."""
    path = Path(figures_dir).joinpath(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
