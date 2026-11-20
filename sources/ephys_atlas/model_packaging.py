"""Write a trained ephys-atlas model out as the publish-ready release directory.

This is the paper-side companion to :mod:`ephysatlas.model_registry` (the public inference API's
*load* path). It assembles ``ephysatlas_model.json`` -- the *publication contract*, a discriminated
union keyed on ``task`` that normalises every model family into one shape so a single load path
serves them all:

    {"task": "region-classification", "granularity": "channel", "model_class": ...,
     "artifacts": {...}, "inputs": {"index": [...], "features": [...]},
     "outputs": {"kind": "categorical", "columns": [...]},
     "config": {"classes": [...], "class_acronyms": [...]}}

It also writes the per-file ``checksums.json`` and the cross-validation ``split.json``, validates
the artifacts a manifest names, and uploads a finished directory to the Hugging Face Hub. Producing
a model is a paper concern; loading one is not, so this lives here and imports the shared read-side
helpers (feature-order digest, acronym lookup, artifact-name constants, the checksum-hasher
whitelist) from the installed public ``ephysatlas`` package.

Adding a family means registering it in :data:`MODEL_CLASS_TASKS` and :data:`TASK_BUILDERS`, and
writing the ``_blocks_*`` builder they point at.
"""

import fnmatch
import hashlib
import json
import logging
import re
from pathlib import Path

import numpy as np

# Read-side surface shared with the load path: these are defined once in the public package so the
# writer here and the verifier there agree by construction.
from ephysatlas.model_registry import (
    CHECKSUM_HASHERS,
    ENCODER_BANK_FILE,
    ENCODER_CONFIDENCE_FILE,
    ENCODER_CONTEXT_FILES,
    ENCODER_STATS_FILE,
    ENCODER_WEIGHTS_FILE,
    MODEL_CHECKSUM_FILE,
    MODEL_MANIFEST_FILE,
    UNIT_AE_FILE,
    UNIT_CONFIG_FILE,
    UNIT_CONTEXT_TRANSFORM_FILE,
    UNIT_MEMBERS_FILE,
    UNIT_SCALER_FILE,
    UNIT_STATS_FILE,
    UNIT_SUBTYPE_PARENT_FILE,
    UNIT_SUBTYPE_WEIGHTS_FILE,
    UNIT_SUBTYPES_FILE,
    UNIT_TYPE_WEIGHTS_FILE,
    UNIT_TYPES_FILE,
    class_acronyms,
    feature_order_sha256,
    read_manifest,
)

logger = logging.getLogger(__name__)

# Hugging Face organisation the models are published under.
DEFAULT_HF_ORG = "int-brain-lab"
# Files kept locally but never published. `predictions.pqt` is tens of MB of out-of-fold
# predictions over real IBL insertions -- useful for reproducibility work in-house, not part
# of what a user needs to run the model. `run/*` is the training scripts' scratch: the spatial
# trainer writes its rolling early-stopping checkpoints to `run/` *inside* the model directory,
# and those carry optimizer state, so they are larger than the released weights and of no use to
# a caller. Because DEFAULT_CHECKSUM_IGNORE extends this tuple, adding a pattern here excludes it
# from the digests as well as the upload -- which is required, not incidental: hashing a file the
# upload drops makes every download fail verification.
DEFAULT_UPLOAD_IGNORE = ("predictions.pqt", ".DS_Store", "*.tmp", "run/*")
# The cross-validation split, published so that "was this scored on held-out probes?" is a
# checkable fact rather than a matter of trusting two scripts seeded their RNG identically.
MODEL_SPLIT_FILE = "split.json"
# Never hashed: the checksum file cannot cover itself; the Hub adds .gitattributes and a
# .cache/ tree to a snapshot; and the upload already drops the rest, so hashing any of it would
# make every download fail verification.
DEFAULT_CHECKSUM_IGNORE = DEFAULT_UPLOAD_IGNORE + (
    MODEL_CHECKSUM_FILE,
    "README.md",
    "LICENSE",
    ".gitattributes",
    ".git/*",
    ".cache/*",
)

# Task discriminators used by the manifest's "task" field.
TASK_REGION_CLASSIFICATION = "region-classification"
TASK_SPATIAL_ENCODING = "spatial-encoding"
TASK_UNIT_ENCODING = "unit-encoding"
# Same prediction as TASK_REGION_CLASSIFICATION -- a region per channel -- but a different model
# and a different contract: a transformer reading the whole probe at once, published as an
# ensemble of per-seed weights. It gets its own task so the card cannot claim the XGBoost
# model's folds and accuracy, and so it publishes to its own repository.
TASK_CHANNEL_TRANSFORMER = "region-classification-transformer"

# Which task a model belongs to, keyed on the MODEL_CLASS recorded in the manifest. Used by
# write_manifest to infer the task when a caller does not pass one explicitly (the region trainer
# and the repackage tool rely on it). One canonical class per family -- the encoders record the
# bare class name their trainers write; the classifier records the fully-qualified XGBoost class.
MODEL_CLASS_TASKS = {
    "xgboost.sklearn.XGBClassifier": TASK_REGION_CLASSIFICATION,
    "NeighborInpaintingModel": TASK_SPATIAL_ENCODING,
    # The unit-level model is several fitted stages (autoencoder, latent scaler, hierarchical
    # mixture, context networks, members readout). One manifest carries one model_class, so the
    # autoencoder -- the entry checkpoint -- is the dispatch key; UnitEncoder loads the other
    # stages beside it.
    "UnitAutoencoder": TASK_UNIT_ENCODING,
    # The channel transformer writes its own manifest in
    # sources/training/train_probe_transformer.py rather than going through write_manifest, so
    # this entry is for completeness and for anyone inferring the task from a model_class.
    "ProbeTransformer": TASK_CHANNEL_TRANSFORMER,
}


def _blocks_region_classification(meta: dict, path_model: Path) -> dict:
    """Return the task-specific manifest blocks for a region-classification model.

    Returns the ``granularity``, ``artifacts``, ``inputs``, ``outputs`` and ``config`` entries,
    which :func:`write_manifest` merges into the shared core.

    ``artifacts`` belongs here rather than in the shared core because its *roles* are
    family-specific: ``folds`` is a cross-validation concept the spatial encoder has no
    analogue for, and that encoder needs roles (context volumes, a neighbour bank) this family
    has never heard of.
    """
    classes = [int(c) for c in meta["CLASSES"]]
    folds_root = path_model.joinpath("folds")
    fold_dirs = (
        sorted(p.name for p in folds_root.glob("FOLD*")) if folds_root.exists() else []
    )
    # Listing the fold directories outright means callers never have to guess a naming pattern
    # or a fold count.
    artifacts = {"weights": "model.ubj", "folds": fold_dirs}
    # Only claim a published split when one is actually there: validate_artifacts would
    # otherwise go looking for a file that was never written.
    if path_model.joinpath(MODEL_SPLIT_FILE).exists():
        artifacts["split"] = MODEL_SPLIT_FILE
    return {
        "granularity": "channel",
        "artifacts": artifacts,
        "inputs": {
            "table": "raw_ephys_features_denoised.pqt",
            # Identity of a row. Differs by granularity: a cluster model would use
            # ["pid", "uuids"], and pid is a plain column in the cluster table.
            "index": ["pid", "channel"],
            "features": list(meta["FEATURES"]),
            # Ordered digest of the list above. The estimator consumes the feature matrix
            # positionally, so an edited or reordered list is a silent wrong-answer bug.
            "feature_order_sha256": feature_order_sha256(meta["FEATURES"]),
        },
        "outputs": {
            # `kind` lets a caller know what predict() returns before running anything.
            "kind": "categorical",
            "columns": [
                "predicted_acronym",
                "predicted_atlas_id",
                "prediction_probability",
                "fold_agreement",
            ],
        },
        "config": {
            "classes": classes,
            "class_acronyms": class_acronyms(classes, meta["REGION_MAP"]),
            "region_map": meta["REGION_MAP"],
            "accuracy": meta.get("ACCURACY"),
        },
    }


def _blocks_spatial_encoding(meta: dict, path_model: Path) -> dict:
    """Return the task-specific manifest blocks for a neighbour-inpainting spatial encoder.

    Note where the ordered feature list goes. The classifier's input *is* the feature matrix, so
    its list lives in ``inputs.features``. This model predicts ephys features *from* position and
    anatomical context, so its features are the **output** -- the input is ``x, y, z``. Putting
    them in ``inputs`` would tell a caller to supply columns the model never reads.

    Args:
        meta (dict): Training metadata. Reads ``FEATURES`` and, when present, the architecture
            keys ``D_MODEL``/``NHEAD``/``DEPTH``.
        path_model (Path): Model directory, scanned for the artifacts that are actually there.

    Returns:
        dict: The ``granularity``, ``artifacts``, ``inputs``, ``outputs`` and ``config`` entries.
    """
    features = [str(f) for f in meta["FEATURES"]]
    weights = (
        ENCODER_WEIGHTS_FILE
        if path_model.joinpath(ENCODER_WEIGHTS_FILE).exists()
        else (
            "SE_model.pth"
            if path_model.joinpath("SE_model.pth").exists()
            else ENCODER_WEIGHTS_FILE
        )
    )
    artifacts = {"weights": weights}
    # Only record what is present. A missing role must not be invented: validate_artifacts
    # would then hunt for a file nobody wrote.
    context = [n for n in ENCODER_CONTEXT_FILES if path_model.joinpath(n).exists()]
    if context:
        artifacts["context"] = context
    for role, name in (
        ("confidence", ENCODER_CONFIDENCE_FILE),
        ("neighbor_bank", ENCODER_BANK_FILE),
        ("stats", ENCODER_STATS_FILE),
        ("split", MODEL_SPLIT_FILE),
    ):
        if path_model.joinpath(name).exists():
            artifacts[role] = name
    results = _result_files(path_model)
    if results:
        artifacts["results"] = results

    architecture = {
        "f_ctx": int(meta.get("F_CTX") or 0) or None,
        "f_ephys": len(features),
        "f_out": len(features),
        "d_model": int(meta.get("D_MODEL", 256)),
        "nhead": int(meta.get("NHEAD", 8)),
        "depth": int(meta.get("DEPTH", 2)),
        "drop": float(meta.get("DROP", 0.1)),
    }
    if "USE_POSITIONS" in meta:
        # Recorded for readers; the loader reads it off the weights.
        architecture["use_positions"] = bool(meta["USE_POSITIONS"])
    return {
        "granularity": "channel",
        "artifacts": artifacts,
        "inputs": {
            "table": "channels.pqt",
            "index": ["pid", "channel"],
            # The real input: a position per channel, in the atlas frame. Metres.
            "columns": ["x", "y", "z"],
        },
        "outputs": {
            "kind": "continuous",
            "columns": features,
            # The digest sits beside the positional list, which for this family is the output.
            "feature_order_sha256": feature_order_sha256(features),
        },
        "config": {
            "architecture": architecture,
            "neighbourhood": {
                # Unit recorded explicitly: ChannelNN works in metres while axial_um is µm, and
                # a bare "radius: 600" would be ambiguous by a factor of a million.
                "radius_um": float(meta.get("RADIUS_UM", 600.0)),
                "m_max": int(meta.get("M_MAX", 64)),
                # Deterministic nearest-M, not the training collate's random subset: a published
                # predict() that returns different numbers each call is a defect. A release can ask
                # for averaged random sets from a fixed seed instead (``prediction``).
                "selection": "nearest",
                "allow_same_probe": bool(meta.get("ALLOW_SAME_PROBE", False)),
            },
            "context": {
                "n_cell_pcs": int(meta.get("N_CELL_PCS", 50)),
                "n_gene_pcs": int(meta.get("N_GENE_PCS", 50)),
                "voxel_um": 200,
                # The atlas volumes the PCA was fitted on, when the trainer recorded them.
                **({"sources": meta["CONTEXT_SOURCES"]} if meta.get("CONTEXT_SOURCES") else {}),
            },
            **_optional_config(meta),
        },
    }


def _result_files(path_model: Path) -> list:
    """Evaluation summaries written under ``results/`` at training time, as model-relative paths."""
    root = path_model.joinpath("results")
    if not root.is_dir():
        return []
    return sorted(p.relative_to(path_model).as_posix() for p in root.rglob("*.json"))


def _optional_config(meta: dict) -> dict:
    """Config blocks only some producers record: preprocessing, confidence model, training data.

    Recorded when present rather than invented, so a repackaged release that never had them does
    not claim settings nobody wrote down.
    """
    out = {}
    for key, block in (
        ("PREPROCESSING", "preprocessing"),
        ("PREDICTION", "prediction"),
        ("CONFIDENCE", "confidence"),
        ("DATA", "data"),
        ("HYPERPARAMETERS", "hyperparameters"),
    ):
        if meta.get(key):
            out[block] = meta[key]
    return out


def _blocks_unit_encoding(meta: dict, path_model: Path) -> dict:
    """Return the task-specific manifest blocks for the unit-level model.

    The model encodes a spike-sorted unit's waveform, 3D ACG and population coupling into a joint
    latent, and models the latents by a hierarchical Gaussian mixture: putative cell types, each
    split into sub-types, with top-down assignment. The sub-type weights at a position depend on
    its molecular context (two context networks: types, and sub-types within a type), and each
    sub-type is read out through its training members. ``predict`` takes positions and returns
    the expected phenotype there, so -- like the spatial encoder -- the ordered feature list is the
    *output*, and the input is ``x, y, z``.

    The recorded unit dataset is not an artifact: it stays on IBL S3 (``data_source``). Only the
    fitted stages, the training units' phenotype features and posteriors (the members readout)
    and summary statistics are published.

    Args:
        meta (dict): Training metadata -- ``FEATURES`` (the phenotype features), ``LATENT_DIM``,
            ``N_TYPES``, ``N_SUBTYPES``, ``PROJECT`` and the ``CHANNEL_MODEL`` (``repo@version``)
            the context volumes and split come from.
        path_model (Path): Model directory, scanned for the artifacts actually present.

    Returns:
        dict: The ``granularity``, ``artifacts``, ``inputs``, ``outputs``, ``config`` and
        ``data_source`` entries.
    """
    features = [str(f) for f in meta["FEATURES"]]
    # Record only what is on disk; a missing role must not be invented.
    artifacts = {}
    for role, name in (
        ("autoencoder", UNIT_AE_FILE),
        ("config", UNIT_CONFIG_FILE),
        ("scaler", UNIT_SCALER_FILE),
        ("types", UNIT_TYPES_FILE),
        ("subtypes", UNIT_SUBTYPES_FILE),
        ("subtype_parent", UNIT_SUBTYPE_PARENT_FILE),
        ("context_transform", UNIT_CONTEXT_TRANSFORM_FILE),
        ("type_weights", UNIT_TYPE_WEIGHTS_FILE),
        ("subtype_weights", UNIT_SUBTYPE_WEIGHTS_FILE),
        ("members", UNIT_MEMBERS_FILE),
        ("stats", UNIT_STATS_FILE),
        ("split", MODEL_SPLIT_FILE),
    ):
        if path_model.joinpath(name).exists():
            artifacts[role] = name
    context = [n for n in ENCODER_CONTEXT_FILES if path_model.joinpath(n).exists()]
    if context:
        artifacts["context"] = context
    results = _result_files(path_model)
    if results:
        artifacts["results"] = results

    config = {
        "architecture": {
            "modalities": list(meta.get("MODALITIES") or ["waveform", "acg", "stpc"]),
            "modality_latent_dim": meta.get("MODALITY_LATENT_DIM"),
            "latent_dim": int(meta.get("LATENT_DIM", 60)),
            "density": "hierarchical Gaussian mixture, full covariances, top-down assignment",
            "n_types": meta.get("N_TYPES"),
            "n_subtypes": meta.get("N_SUBTYPES"),
            "max_subtypes_per_type": meta.get("MAX_SUBTYPES"),
            "min_units_per_subtype": meta.get("MIN_UNITS_PER_SUBTYPE"),
        },
        "context": {
            "n_cell_pcs": int(meta.get("N_CELL_PCS", 50)),
            "n_gene_pcs": int(meta.get("N_GENE_PCS", 50)),
            "conditions": (
                "the sub-type weights gamma_k(x) gamma_j|k(x) only; the type and sub-type means "
                "and covariances are global"
            ),
            "source_model": meta.get("CHANNEL_MODEL"),
        },
        "readout": {
            "method": "members",
            "description": (
                "each sub-type is represented by its training units, from anywhere in the brain, "
                "weighted by their top-down posterior of the sub-type"
            ),
        },
        **_optional_config(meta),
    }
    return {
        "granularity": "unit",
        "artifacts": artifacts,
        "inputs": {
            "index": ["pid", "cluster"],
            # predict(): a position per row, metres, IBL/Allen frame.
            "columns": ["x", "y", "z"],
            # encode(): per-unit arrays, not a flat feature table.
            "modalities": list(meta.get("MODALITIES") or ["waveform", "acg", "stpc"]),
        },
        "outputs": {
            "kind": "continuous",
            "columns": features,
            "feature_order_sha256": feature_order_sha256(features),
            "latent_dim": int(meta.get("LATENT_DIM", 60)),
        },
        "config": config,
        # The recorded dataset stays on S3 under IBL's access controls and is never republished
        # on the Hub; only atlas-wide diagnostics (and retraining) need it.
        "data_source": {
            "backend": "s3-ibl",
            "project": str(meta.get("PROJECT", "ibl_neuropixel_brainwide_01")),
            "requires_one": True,
        },
    }


# One entry per model family. The transport layer above never changes.
TASK_BUILDERS = {
    TASK_REGION_CLASSIFICATION: _blocks_region_classification,
    TASK_SPATIAL_ENCODING: _blocks_spatial_encoding,
    TASK_UNIT_ENCODING: _blocks_unit_encoding,
}


def check_versions(model_version: str, data_vintage: str) -> None:
    """Refuse a model version that is not ``X.Y.Z`` or a data vintage that is not ``YYYY_Www``.

    The model version is the Hub tag a model is published under; the data vintage is the feature
    release it was trained on. Their formats keep the two from being swapped.

    Raises:
        ValueError: Naming the value that is not in its format.
    """
    if not re.fullmatch(r"\d+\.\d+\.\d+", str(model_version)):
        raise ValueError(f"model version {model_version!r} is not X.Y.Z, e.g. 0.0.1")
    if not re.fullmatch(r"\d{4}_W\d{2}", str(data_vintage)):
        raise ValueError(f"data vintage {data_vintage!r} is not YYYY_Www, e.g. 2026_W42")


def write_manifest(
    path_model: Path,
    meta: dict,
    *,
    task: str = None,
    method: str = None,
    compatibility: dict = None,
) -> dict:
    """Assemble the publication manifest from an in-memory ``meta`` dict and write it.

    This is the pure assembler at the heart of packaging. It takes the training values
    already in hand (the ``meta`` dict) and adds what inference needs but training leaves
    implicit: which files hold the weights, which fold directories exist, the row identity
    and feature list, what ``predict`` returns, the training-time package versions, and (for
    classifiers) the region acronyms. It then writes ``ephysatlas_model.json``.

    It reads nothing off disk except to *scan the model directory for artifacts* -- the
    ``_blocks_*`` builders list the folds / checkpoints actually present. In particular it
    does **not** read ``meta.yaml``: every producer (the training scripts and the repackage
    tool) passes the values directly.

    Args:
        path_model (Path): Model directory to write the manifest into, and to scan for
            artifacts. Optionally holds a ``folds/`` subdirectory.
        meta (dict): Training metadata in the UPPER_CASE ``meta.yaml``-style shape (``MODEL_CLASS``,
            ``MODEL_VERSION``, ``DATA_VINTAGE``, ``FEATURES`` ...) that the ``_blocks_*`` task
            builders read from.
        task (str, optional): Task discriminator. Inferred from ``MODEL_CLASS`` if omitted.
        method (str, optional): Semantic label for the approach -- ``"xgboost"``,
            ``"transformer"``, ``"ridge"``, ``"regionmean"``, ``"hierarchical_gmm"``. Distinct from
            ``model_class``, which is the fully-qualified implementation class used for
            loader dispatch: two methods can share one ``model_class`` (the channel and
            cluster inpainting encoders are both ``NeighborInpaintingModel``, separated by
            ``granularity``), and ``model_class`` changes under refactoring while ``method``
            is the stable label used in listings and citations.
        compatibility (dict, optional): e.g. ``{"probe": ["NP1"], "species": ["mouse"]}``.
            Recorded when given — omitted rather than guessed, since applying a model outside
            its compatibility is a silent failure.

    Returns:
        dict: The manifest, also written to ``path_model/ephysatlas_model.json``.

    Raises:
        ValueError: If the task cannot be inferred, or has no registered builder, or a version is
            not in its format (see :func:`check_versions`).
    """
    path_model = Path(path_model)
    check_versions(meta["MODEL_VERSION"], meta["DATA_VINTAGE"])

    model_class = meta.get("MODEL_CLASS")
    task = task or MODEL_CLASS_TASKS.get(model_class)
    if task is None:
        raise ValueError(
            f"cannot infer task for MODEL_CLASS {model_class!r}; pass task= explicitly. "
            f"Known: {sorted(MODEL_CLASS_TASKS)}"
        )
    if task not in TASK_BUILDERS:
        raise ValueError(
            f"no builder for task {task!r}; known: {sorted(TASK_BUILDERS)}"
        )

    index = {
        "model_id": path_model.name,
        "task": task,
        "model_class": model_class,
        "model_version": meta["MODEL_VERSION"],
        "data_vintage": meta["DATA_VINTAGE"],
        # `artifacts` is supplied by the task builder below -- its roles differ per family.
        "training": {
            "random_seed": meta.get("RANDOM_SEED"),
            **(meta.get("TRAINING") or {}),
        },
        "environment": _environment(),
    }
    if method is not None:
        index["method"] = method
    if compatibility is not None:
        index["compatibility"] = compatibility
    index.update(TASK_BUILDERS[task](meta, path_model))

    path_model.joinpath(MODEL_MANIFEST_FILE).write_text(
        json.dumps(index, indent=2) + "\n"
    )
    logger.info(f"wrote {path_model.joinpath(MODEL_MANIFEST_FILE)}")
    return index


def _is_ignored(relative_posix: str, patterns) -> bool:
    """True when a model-relative path matches any ignore pattern.

    Matches against both the full relative path and the bare filename, so ``"*.tmp"`` catches
    a nested ``folds/FOLD00/x.tmp`` and ``".cache/*"`` catches a whole subtree.
    """
    name = relative_posix.rsplit("/", 1)[-1]
    return any(
        fnmatch.fnmatch(relative_posix, pattern) or fnmatch.fnmatch(name, pattern)
        for pattern in patterns
    )


def _iter_model_files(path_model: Path, ignore_patterns) -> list:
    """Every publishable file in a model directory, sorted by relative path."""
    files = []
    for path in path_model.rglob("*"):
        if not path.is_file():
            continue
        relative = path.relative_to(path_model).as_posix()
        if _is_ignored(relative, ignore_patterns):
            continue
        files.append((relative, path))
    return sorted(files, key=lambda item: item[0])


def write_checksums(
    path_model: Path, algo: str = "sha1", ignore_patterns=DEFAULT_CHECKSUM_IGNORE
) -> Path:
    """Record a per-file digest of every publishable file in a model directory.

    Write this **last**, after the manifest, model card and golden example exist: the digests
    cover whatever is on disk at the time, so anything written afterwards ships unverified.
    ``ephysatlas_model.json`` is deliberately covered -- it is the publication contract, so
    tampering with it has to be detectable.

    Hashing goes through the same iblutil function
    :func:`ephysatlas.model_registry.verify_checksums` resolves for ``algo`` (see
    :data:`ephysatlas.model_registry.CHECKSUM_HASHERS`), so writer and verifier agree by
    construction. ``sha1`` is the default: these detect accidental corruption (a truncated
    download, a dropped file), not tampering, so a fast, short digest is the natural choice.

    Args:
        path_model (Path): Model directory to scan.
        algo (str, optional): Digest name, one of the verifier's known hashers
            (:data:`CHECKSUM_HASHERS`). Defaults to ``"sha1"``.
        ignore_patterns (Iterable[str], optional): Globs to skip. Defaults to
            :data:`DEFAULT_CHECKSUM_IGNORE`, which excludes the checksum file itself and
            everything the upload drops or the Hub adds.

    Returns:
        Path: The written ``checksums.json``.
    """
    hasher = CHECKSUM_HASHERS[algo]
    path_model = Path(path_model)
    files = [
        {"path": relative, "hash": hasher(path), "bytes": path.stat().st_size}
        for relative, path in _iter_model_files(path_model, ignore_patterns)
    ]
    out = path_model.joinpath(MODEL_CHECKSUM_FILE)
    out.write_text(json.dumps({"algo": algo, "files": files}, indent=2) + "\n")
    logger.info(f"wrote {out} covering {len(files)} files ({algo})")
    return out


# Roles a seed ensemble stores once per seed rather than once at the model root, i.e. the ones
# ProbeTransformerClassifier._load_seed joins onto each `artifacts.seeds` directory.
_SEED_LOCAL_ROLES = ("weights", "scaler")


def _artifact_paths(path_model: Path, role: str, value, artifacts: dict = None) -> list:
    """Resolve one ``artifacts`` entry to the paths it names.

    Args:
        path_model (Path): Model directory the manifest belongs to.
        role (str): The artifacts key, used only for error messages.
        value: A path string, or a list of names.
        artifacts (dict, optional): The whole ``artifacts`` block, so an entry can be resolved
            in the light of its siblings. Only ``seeds`` is consulted: it marks the layout as a
            seed ensemble, in which ``weights`` and ``scaler`` are per-seed basenames rather
            than model-relative paths.

    Returns:
        list[Path]: Absolute paths the entry refers to.

    Raises:
        TypeError: On any other shape, so a future nested layout fails loudly here rather than
            passing validation silently.
    """
    seeds = (artifacts or {}).get("seeds") or []
    if isinstance(value, str):
        if seeds and role in _SEED_LOCAL_ROLES:
            # A seed ensemble ships one copy of these per seed and none at the root: the
            # manifest stores "best_model.pt" while the file is SEED00/best_model.pt.
            # ProbeTransformerClassifier._load_seed joins them onto each seed directory, and
            # this must agree with it -- resolving them against the root instead rejects a
            # release the loader reads perfectly well. Checking them inside every seed also
            # covers the `seeds` entries themselves: a seed that lost its weights, or that is
            # a plain file rather than a directory, fails here.
            return [path_model.joinpath(seed, value) for seed in seeds]
        # rstrip("/") so a directory entry such as "atlas_pca/" resolves.
        return [path_model.joinpath(value.rstrip("/"))]
    if isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        if role == "folds":
            # Fold entries are bare directory names, not model-relative paths: the manifest
            # stores "FOLD00" while the directory is folds/FOLD00. RegionClassifier._fold_dirs
            # re-derives the same prefix, and this must agree with it.
            folds_root = path_model.joinpath("folds")
            base = folds_root if folds_root.is_dir() else path_model
            # Agree with the loader's *predicate*, not just its path prefix. _fold_dirs keeps a
            # fold only when it holds its weights (folds ship weights only, no meta.yaml), so
            # checking mere directory existence would pass a fold the loader then silently
            # drops -- quietly averaging fewer folds than the manifest and card advertise, and
            # reporting a fold_agreement computed over them.
            return [base.joinpath(name, "model.ubj") for name in value]
        return [path_model.joinpath(name) for name in value]
    raise TypeError(
        f"artifacts[{role!r}] has unsupported type {type(value).__name__}; expected a path "
        f"string or a list of strings"
    )


def validate_artifacts(path_model: Path, index: dict = None) -> bool:
    """Check that every path the manifest's ``artifacts`` block names exists on disk.

    This is the one validation that works for any model family, whatever its roles are, and it
    is what catches a needed file being dropped by ``DEFAULT_UPLOAD_IGNORE`` or a botched
    upload -- a repository that looks complete and fails only when a stranger loads it.

    Deliberately **not** called on the load path. A fold-only publication legitimately has no
    root ``model.ubj``, and ``RegionClassifier._model_dirs`` already raises a better-targeted
    error for that case.

    Args:
        path_model (Path): Model directory.
        index (dict, optional): Parsed manifest. Read from disk when omitted.

    Returns:
        bool: True when everything named is present, and when there is no manifest or no
        ``artifacts`` block to check.

    Raises:
        FileNotFoundError: Naming each missing role and its path.
        TypeError: On an artifacts value that is neither a string nor a list of strings.
    """
    path_model = Path(path_model)
    index = index if index is not None else read_manifest(path_model)
    artifacts = (index or {}).get("artifacts") or {}
    if not artifacts:
        return True

    missing = []
    for role, value in artifacts.items():
        for target in _artifact_paths(path_model, role, value, artifacts):
            if not target.exists():
                missing.append(f"{role} -> {target.relative_to(path_model).as_posix()}")
    if missing:
        raise FileNotFoundError(
            f"{path_model.name}: manifest artifacts missing on disk: "
            + "; ".join(missing)
        )
    return True


def write_split(
    path_model: Path,
    pids,
    ifold,
    random_seed: int = None,
    n_folds: int = None,
) -> Path:
    """Publish the cross-validation split as ``split.json``.

    The manifest's ``training.hash_training`` proves two runs used the same split but cannot
    say *which* insertions were held out. This records the pid lists themselves, so a reader
    can verify held-out status instead of trusting it.

    Args:
        path_model (Path): Model directory to write into.
        pids: Insertion pids in the order the training run used them -- i.e. **after** the
            seeded shuffle. Order is preserved rather than sorted, because
            ``iblutil.numerical.hash_uuids`` is order-sensitive and sorting here would make
            ``meta.yaml``'s hashes unreproducible from this file.
        ifold: Per-pid fold index, aligned with ``pids``.
        random_seed (int, optional): Seed that produced the shuffle.
        n_folds (int, optional): Fold count. Inferred from ``ifold`` when omitted.

    Returns:
        Path: The written ``split.json``.

    Raises:
        ValueError: If a pid is not a UUID string, naming the offender -- ``hash_uuids``
            otherwise raises a bare "badly formed hexadecimal UUID string" with no clue which
            pid caused it.
    """
    from iblutil.numerical import hash_uuids

    path_model = Path(path_model)
    pids = [str(p) for p in np.asarray(pids, dtype=object)]
    ifold = np.asarray(ifold)
    # Enforced, not merely documented: the fold masks below are built with zip(), which stops at
    # the shorter sequence. A caller whose ifold was derived from a filtered pid list would
    # otherwise get a split.json listing every pid while the folds account for only some of
    # them -- self-contradictory, yet stamped with a valid split_sha256.
    if len(pids) != ifold.size:
        raise ValueError(
            f"pids and ifold must be aligned: got {len(pids)} pids and {ifold.size} fold "
            f"indices. A split recorded from mismatched inputs silently omits insertions."
        )
    if not pids:
        raise ValueError("cannot record a split for zero insertions")
    n_folds = int(n_folds) if n_folds is not None else int(ifold.max()) + 1

    def _hash(subset):
        """hash_uuids over one pid list, re-raising with the offending pid named."""
        try:
            return hash_uuids(subset)
        except ValueError as e:
            offenders = [p for p in subset if not _looks_like_uuid(p)]
            raise ValueError(
                f"cannot hash the split: {len(offenders)} pid(s) are not UUIDs "
                f"({offenders[:3]}): {e}"
            ) from e

    folds = []
    for i in range(n_folds):
        is_test = ifold == i
        test_pids = [p for p, flag in zip(pids, is_test) if flag]
        train_pids = [p for p, flag in zip(pids, is_test) if not flag]
        folds.append(
            {
                "fold": i,
                "train_pids": train_pids,
                "test_pids": test_pids,
                "hash_training": _hash(train_pids),
                "hash_testing": _hash(test_pids),
            }
        )

    payload = {
        "n_folds": n_folds,
        "random_seed": random_seed,
        "split_unit": "probe_insertion_pid",
        "fold_assignment": "contiguous blocks of the seeded shuffle of pids",
        "pids": pids,
        "folds": folds,
    }
    payload["split_sha256"] = split_digest(payload)
    out = path_model.joinpath(MODEL_SPLIT_FILE)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    logger.info(f"wrote {out} for {len(pids)} insertions over {n_folds} folds")
    return out


def split_digest(payload: dict) -> str:
    """Digest a split payload so that the same split always hashes identically.

    Canonical JSON -- sorted keys, no whitespace -- so two runs that held out the same
    insertions agree on the digest regardless of key order or formatting. This is what
    ``figures/_release.check_split_agreement`` compares on its fast path, so the k-fold writer
    here and the per-family writers in :mod:`ephys_atlas.release` must compute it the same way;
    hence one function rather than the expression repeated at each site.

    Note this is a paper-internal digest over an in-memory payload, unrelated to the per-file
    ``checksums.json`` digests (:func:`write_checksums`), which hash files and are sha1.

    Args:
        payload (dict): The split payload, *before* its own ``split_sha256`` key is added.

    Returns:
        str: 64-character hex sha256.
    """
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def read_split(path_model: Path):
    """Read ``split.json`` if the release ships one.

    Args:
        path_model (Path): Model directory.

    Returns:
        dict or None: The parsed split payload (``pids``, ``folds`` and the self-describing
        labels), or None when the model publishes no split.
    """
    path = Path(path_model).joinpath(MODEL_SPLIT_FILE)
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _looks_like_uuid(value: str) -> bool:
    """True when a string parses as a UUID, used only to name offenders in an error."""
    import uuid

    try:
        uuid.UUID(hex=str(value))
        return True
    except (ValueError, AttributeError, TypeError):
        return False


def _environment() -> dict:
    """Record the versions that matter for reloading a model faithfully.

    Read from distribution metadata rather than by importing each package. Importing them would
    make packaging *any* model load xgboost, and on macOS arm64 xgboost and torch cannot coexist
    in one process -- they bring incompatible OpenMP runtimes and segfault at the first torch
    tensor copy. Recording a version must not decide which model families can be packaged.
    """
    import importlib.metadata
    import platform

    def _v(distribution_name):
        try:
            return importlib.metadata.version(distribution_name)
        except Exception:  # noqa: BLE001 - absent packages are simply not recorded
            return None

    return {
        "python": platform.python_version(),
        "xgboost": _v("xgboost"),
        "scikit_learn": _v("scikit-learn"),
        "numpy": _v("numpy"),
        "pandas": _v("pandas"),
        "torch": _v("torch"),
        "ephysatlas": _v("ibleatools"),
        # Atlas coordinates, and the MERFISH / AGEA volumes the context volumes are built from.
        "iblatlas": _v("iblatlas"),
    }


def upload_model(
    repo_id: str,
    path_model: Path,
    revision: str = None,
    message: str = "",
    token: str = None,
    ignore_patterns=DEFAULT_UPLOAD_IGNORE,
    replace: bool = False,
):
    """Upload a local model directory to the Hugging Face Hub, privately. Requires a write token.

    Creates the repository (private) if it does not exist, pushes the folder to ``main``, then tags
    that commit with ``revision``. Uploading to ``main`` and tagging on top is deliberate: ``main``
    always holds the recommended model, while each version tag is an immutable revision a paper can
    cite. Pushing straight to a version branch would leave ``main`` empty, so ``load_pretrained``
    without an explicit revision would find nothing.

    The repository is created **private** and stays private -- make it public in the Hugging Face
    web UI once its contents have been reviewed. Nothing here flips visibility.

    Args:
        repo_id (str): Target repository, ``owner/name``.
        path_model (Path): Local model directory to upload.
        revision (str, optional): Version tag to create, e.g. ``"0.0.1"``.
        message (str, optional): Commit message.
        token (str, optional): Write-scoped access token.
        ignore_patterns (Iterable[str], optional): Glob patterns kept out of the upload.
            Defaults to :data:`DEFAULT_UPLOAD_IGNORE`.
        replace (bool, optional): Make ``main`` mirror ``path_model`` exactly, deleting in the same
            commit every remote file the new release does not contain (the Hub never deletes
            ``.gitattributes``). Without it, files of the previous release that the new one no
            longer ships -- e.g. an old ``meta.yaml`` or training checkpoints -- stay on ``main``
            and end up inside the new version tag.

    Returns:
        The value returned by ``HfApi.upload_folder``.
    """
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    ignore_patterns = list(ignore_patterns or [])

    api.create_repo(repo_id=repo_id, repo_type="model", private=True, exist_ok=True)
    # An existing repository keeps its visibility: say which one this upload lands in.
    try:
        visibility = "private" if api.repo_info(repo_id=repo_id).private else "PUBLIC"
    except Exception:  # noqa: BLE001 - informational only
        visibility = "visibility unknown"
    logger.info(f"repository {repo_id} ready ({visibility})")

    if ignore_patterns:
        logger.info(f"not uploading: {ignore_patterns}")
    commit = api.upload_folder(
        repo_id=repo_id,
        folder_path=str(path_model),
        commit_message=message or f"Publish {path_model.name}",
        ignore_patterns=ignore_patterns,
        delete_patterns="*" if replace else None,
    )
    logger.info(f"uploaded {path_model.name} to {repo_id}@main")

    if revision:
        try:
            api.create_tag(repo_id=repo_id, tag=revision, repo_type="model")
            logger.info(f"tagged {revision}")
        except Exception as e:  # noqa: BLE001 - an existing tag must not be moved silently
            logger.warning(
                f"could not create tag {revision!r} ({type(e).__name__}: {e}). "
                f"If it already exists it still points at its original commit -- tags are "
                f"meant to be immutable, so publish under a new revision or delete the tag "
                f"deliberately."
            )
    return commit
