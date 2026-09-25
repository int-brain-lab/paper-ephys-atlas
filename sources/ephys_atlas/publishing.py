"""Package a trained ephys-atlas model directory for the Hugging Face Hub, and upload it.

Takes a local model directory that already holds its weights and ``ephysatlas_model.json`` (written
by a training script) and makes it self-describing and self-testing:

1. ``README.md`` -- Hugging Face model card with YAML frontmatter, rendered from
   ``model_cards/<task>.md`` beside this module.
2. ``LICENSE`` -- CC-BY-4.0 notice.
3. ``example/`` -- a small sample input and the model's golden output on it, so ``selftest()``
   can detect drift. The model is self-tested against it straight away.
4. ``checksums.json`` -- per-file digests, written last and verified on every load.

:func:`package_model` does all of that offline; :func:`publish_model` uploads the packaged
directory. The command-line entry point is ``sources/scripts/publish_model_to_hf.py``; the training
scripts under ``scripts/`` call these functions directly.

Model wrappers (``RegionClassifier`` pulls xgboost, the encoders pull torch) are imported lazily
inside the functions that use them: on macOS arm64 the two runtimes segfault if loaded into one
process, and a single publish run only ever touches one family.
"""

import json
import logging
import os
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.data
import numpy as np
import pandas as pd
from ephysatlas import model_registry

from ephys_atlas import model_packaging

_logger = logging.getLogger(__name__)

LICENSE_TEXT = """Creative Commons Attribution 4.0 International (CC-BY-4.0)

You are free to share and adapt this material for any purpose, including commercially,
provided you give appropriate credit.

Full licence text: https://creativecommons.org/licenses/by/4.0/legalcode
"""

# One Markdown template per task, named for the task string verbatim, shipped with the package so
# the published prose can be read and diffed as the document it is.
_CARD_DIR = Path(__file__).resolve().parent.joinpath("model_cards")


def build_example(path_model: Path, path_features: Path, n_channels: int, seed: int = 0):
    """Write a small real feature sample plus its golden predictions.

    Args:
        path_model (Path): Model directory to write ``example/`` into.
        path_features (Path): An ``agg_full`` features directory to sample from.
        n_channels (int): Number of channels to include.
        seed (int, optional): Sampling seed, so the sample is reproducible.

    Returns:
        Path: The ``example/`` directory.
    """
    from ephysatlas.regionclassifier import RegionClassifier

    index = json.loads(path_model.joinpath(model_registry.MODEL_MANIFEST_FILE).read_text())
    feature_names = index["inputs"]["features"]
    brain_atlas = ephysatlas.anatomy.ClassifierAtlas()
    df = ephysatlas.data.read_features_from_disk(
        path_features, brain_atlas=brain_atlas, strict=False
    )
    missing = [c for c in feature_names if c not in df.columns]
    if missing:
        raise ValueError(f"features directory lacks columns the model needs: {missing}")

    # Sample whole channels at random but deterministically, spanning many insertions.
    rng = np.random.default_rng(seed)
    take = rng.choice(df.shape[0], size=min(n_channels, df.shape[0]), replace=False)
    sample = df.iloc[np.sort(take)].loc[:, feature_names]

    example = path_model.joinpath("example")
    example.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(example.joinpath("features_sample.parquet"))

    # Golden output, produced by the very model being published.
    predictions = RegionClassifier(path_model).predict(sample)
    predictions.to_parquet(example.joinpath("expected_predictions.parquet"))
    _logger.info(f"wrote example/ with {len(sample)} channels")
    return example


def build_encoder_example(
    path_model: Path, index: dict, path_features: Path, n_channels: int, seed: int = 0
):
    """Write a small position sample plus the encoder's golden predictions.

    Unlike the classifier example, the sample holds channel *positions* (``x, y, z``): the
    encoder predicts features from them. It is written to ``example/features_sample.parquet``
    all the same, because ``SpatialEncoder.selftest`` -- shared machinery with the classifier --
    looks for that name.

    Positions are the only thing needed, and they live in ``channels.pqt`` -- so this reads that
    directly rather than joining the feature tables (no brain atlas, no feature validation).

    Args:
        path_model (Path): Model directory to write ``example/`` into.
        index (dict): The manifest, passed to the model to produce the golden output.
        path_features (Path): An ``agg_full`` features directory to sample positions from.
        n_channels (int): Number of channels to include.
        seed (int, optional): Sampling seed, so the sample is reproducible.

    Returns:
        Path: The ``example/`` directory.
    """
    from ephysatlas.models.encoder_inpainting import SpatialEncoder

    chans = pd.read_parquet(Path(path_features).joinpath("channels.pqt"))
    df = chans.loc[:, ["x", "y", "z"]].dropna()
    # Sample whole channels deterministically, spanning many insertions.
    rng = np.random.default_rng(seed)
    take = rng.choice(df.shape[0], size=min(n_channels, df.shape[0]), replace=False)
    sample = df.iloc[np.sort(take)].loc[:, ["x", "y", "z"]]

    example = path_model.joinpath("example")
    example.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(example.joinpath("features_sample.parquet"))

    # Golden output, produced by the very model being published.
    predictions = SpatialEncoder(path_model, index=index).predict(sample)
    predictions.to_parquet(example.joinpath("expected_predictions.parquet"))
    _logger.info(f"wrote example/ with {len(sample)} channels")
    return example


def atlas_positions(n: int, seed: int = 0) -> pd.DataFrame:
    """Random positions inside the brain (non-void Allen voxels), in metres, IBL frame.

    Used where a model's input is a position and no recording is needed to exercise it.
    """
    from iblatlas.atlas import AllenAtlas

    brain_atlas = AllenAtlas(25)
    inside = np.flatnonzero(brain_atlas.label.ravel() != 0)
    rng = np.random.default_rng(seed)
    take = np.sort(rng.choice(inside, size=min(int(n), inside.size), replace=False))
    # AllenAtlas volumes are indexed [ap, ml, dv]; i2xyz takes (ml, ap, dv) indices.
    iap, iml, idv = np.unravel_index(take, brain_atlas.label.shape)
    xyz = brain_atlas.bc.i2xyz(np.column_stack([iml, iap, idv]).astype(float))
    return pd.DataFrame(
        xyz.astype(np.float64),
        index=pd.RangeIndex(len(xyz), name="sample"),
        columns=["x", "y", "z"],
    )


def build_unit_example(path_model: Path, index: dict, n_positions: int, seed: int = 0, n_units: int = 16):
    """Write the unit model's golden example: positions -> phenotypes, and units -> latents.

    Neither half needs IBL data: positions are random in-brain atlas voxels, and the units are
    synthetic (random max-abs normalized waveforms, ACGs and stPC of the shapes the model expects),
    which pins the autoencoder and the latent scaler just as well as real units would. So the
    golden reproduces offline, which is what ``UnitEncoder.selftest`` checks.

    Args:
        path_model (Path): Model directory to write ``example/`` into.
        index (dict): The manifest.
        n_positions (int): Number of positions to include.
        seed (int, optional): Sampling seed, so the sample is reproducible.
        n_units (int, optional): Number of synthetic units to include.

    Returns:
        Path: The ``example/`` directory.
    """
    from ephysatlas.models import unit_encoder

    encoder = unit_encoder.UnitEncoder(path_model, index=index)
    example = path_model.joinpath("example")
    example.mkdir(parents=True, exist_ok=True)

    positions = atlas_positions(n_positions, seed)
    positions.to_parquet(path_model.joinpath(unit_encoder.EXAMPLE_POSITIONS))
    encoder.predict(positions).to_parquet(path_model.joinpath(unit_encoder.EXAMPLE_PREDICTIONS))

    cfg = encoder.cfg
    rng = np.random.default_rng(seed)
    waveform = rng.normal(size=(n_units, *cfg.waveform_shape)).astype(np.float32)
    waveform /= np.abs(waveform).max(axis=tuple(range(1, waveform.ndim)), keepdims=True)
    units = {"waveform": waveform}
    if cfg.use_acg:
        units["acg"] = np.abs(rng.normal(size=(n_units, *cfg.acg_shape))).astype(np.float32)
    if cfg.use_stpc:
        units["stpc"] = rng.normal(size=(n_units, *cfg.stpc_shape)).astype(np.float32)
    np.savez(path_model.joinpath(unit_encoder.EXAMPLE_UNITS), **units)
    latents = encoder.encode(units["waveform"], units.get("acg"), units.get("stpc"))
    np.save(path_model.joinpath(unit_encoder.EXAMPLE_LATENTS), latents)
    _logger.info(f"wrote example/ with {len(positions)} positions and {n_units} synthetic units")
    return example


def build_transformer_example(
    path_model: Path, index: dict, path_features: Path, n_channels: int, seed: int = 0
):
    """Write a small real feature sample plus its golden predictions, for the channel transformer.

    Samples **whole probes**, not channels scattered across insertions the way the region
    classifier's example does. This model attends across an entire probe at once, so what it
    predicts for one channel depends on which other channels share its ``pid``: a sample of loose
    channels would be a handful of nonsense probes, and its golden output would pin nothing worth
    pinning.

    Args:
        path_model (Path): Model directory to write ``example/`` into.
        index (dict): Parsed manifest, read for the feature list and the position column.
        path_features (Path): An ``agg_full`` features directory to sample from.
        n_channels (int): Approximate channel budget; whole probes are taken until it is met.
        seed (int, optional): Probe-selection seed, so the sample is reproducible.

    Returns:
        Path: The ``example/`` directory.
    """
    from ephysatlas.models.probe_transformer import ProbeTransformerClassifier

    feature_names = list(index["inputs"]["features"])
    position_column = index["inputs"].get("position_column", "axial_um")
    brain_atlas = ephysatlas.anatomy.ClassifierAtlas()
    df = ephysatlas.data.read_features_from_disk(
        path_features, brain_atlas=brain_atlas, strict=False
    )
    missing = [c for c in feature_names + [position_column] if c not in df.columns]
    if missing:
        raise ValueError(f"features directory lacks columns the model needs: {missing}")

    # Whole probes, chosen deterministically, until the channel budget is met.
    rng = np.random.default_rng(seed)
    pids = df.index.get_level_values(0).unique().to_numpy()
    rng.shuffle(pids)
    take, total = [], 0
    for pid in pids:
        if total >= n_channels:
            break
        take.append(pid)
        total += int((df.index.get_level_values(0) == pid).sum())
    sample = df.loc[
        df.index.get_level_values(0).isin(take), feature_names + [position_column]
    ]

    example = path_model.joinpath("example")
    example.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(example.joinpath("features_sample.parquet"))

    # Golden output, from the very model being published. Pinned to the ensemble, because that is
    # the estimator selftest() re-runs.
    predictions = ProbeTransformerClassifier(path_model, index=index).predict(
        sample, estimator="ensemble"
    )
    predictions.to_parquet(example.joinpath("expected_predictions.parquet"))
    _logger.info(f"wrote example/ with {len(sample)} channels from {len(take)} probe(s)")
    return example


def _render_card(task: str, values: dict) -> str:
    """Fill the Markdown template for one task with the values its renderer collected.

    The only place that knows the template-file convention (``model_cards/<task>.md``), so no
    renderer spells out a path.

    Args:
        task (str): Task discriminator, which is also the template's filename stem.
        values (dict): Placeholder values, from that task's ``_values_*`` function.

    Returns:
        str: The rendered model card.

    Raises:
        FileNotFoundError: If the template file is absent. This is the failure mode of a
            *registered* renderer whose template is missing, and is deliberately distinct from an
            unregistered task -- :func:`write_card` raises NotImplementedError for that.
        KeyError: If the template names a placeholder the renderer did not supply. Letting it
            escape is the point: the alternative is publishing a card with a literal
            ``{n_folds}`` in it.
    """
    template = _CARD_DIR.joinpath(f"{task}.md")
    if not template.exists():
        raise FileNotFoundError(
            f"no card template for task {task!r} at {template}. Every task in CARD_RENDERERS "
            f"needs a Markdown template beside the script, named for the task."
        )
    return template.read_text().format(**values)


def _values_classifier_card(index: dict, repo_id: str, revision: str) -> dict:
    """Placeholder values for the region-classification card, read off its manifest."""
    training = index.get("training") or {}
    config = index["config"]
    return dict(
        vintage=index["vintage"],
        region_map=config["region_map"],
        repo_id=repo_id,
        revision=revision or "main",
        n_folds=len(index["artifacts"]["folds"]) or 1,
        n_features=len(index["inputs"]["features"]),
        n_classes=len(config["classes"]),
        accuracy=config.get("accuracy") or float("nan"),
        training_size=training.get("training_size", "n/a"),
        model_id=index["model_id"],
    )


def _values_encoder_card(index: dict, repo_id: str, revision: str) -> dict:
    """Placeholder values for the spatial-encoding card, read off its manifest.

    Reads the ordered feature list from ``outputs`` (not ``inputs``: this family predicts
    features *from* position) and the neighbourhood settings from ``config``.
    """
    config = index.get("config") or {}
    outputs = index.get("outputs") or {}
    artifacts = index.get("artifacts") or {}
    neighbourhood = config.get("neighbourhood") or {}
    return dict(
        vintage=index["vintage"],
        repo_id=repo_id,
        revision=revision or "main",
        n_features=len(outputs.get("columns") or []),
        weights=artifacts.get("weights", model_registry.ENCODER_WEIGHTS_FILE),
        radius_um=neighbourhood.get("radius_um", 600.0),
        m_max=neighbourhood.get("m_max", 64),
        model_id=index["model_id"],
    )


def _values_unit_card(index: dict, repo_id: str, revision: str) -> dict:
    """Placeholder values for the unit-encoding card, read off its manifest."""
    outputs = index.get("outputs") or {}
    config = index.get("config") or {}
    architecture = config.get("architecture") or {}
    context = config.get("context") or {}
    training = index.get("training") or {}
    readout = config.get("readout") or {}
    n_features = len(outputs.get("columns") or [])
    features = ", ".join(f"`{f}`" for f in outputs.get("columns") or [])
    if readout:
        readout_description = (
            f"a **context-local exemplar readout** maps the model back to {n_features} "
            f"interpretable waveform features: {features}. At a position, each component is "
            f"represented by its training members whose molecular context resembles the "
            f"position's (the {readout.get('neighbours')} nearest in a "
            f"{readout.get('key_dim')}-d context key, shrunk toward all of the component's "
            "members -- the more so the farther the context lies from the training data, and "
            "entirely where there is no context). So the context sets the mixture weights "
            "**and** selects which training exemplars represent each component; the latent "
            "density depends on it only through the weights"
        )
        sample_quickstart = (
            "draws = model.sample(df, n_samples=16)                   "
            "# training units drawn from the predictive distribution\n"
        )
        bank_description = (
            "standardised latents, phenotype features, GMM components and context keys of the "
            "training units (the exemplars; part of the model, like the stored points of any "
            "nearest-neighbour model)"
        )
    else:
        readout_description = (
            f"a distance-weighted **k={architecture.get('knn_k', 20)} nearest-neighbour "
            f"projection** onto training units maps latents back to {n_features} interpretable "
            f"waveform features: {features}"
        )
        sample_quickstart = ""
        bank_description = (
            "standardised latents and phenotype features of the training units (the kNN "
            "exemplars; part of the model, like the stored points of any nearest-neighbour model)"
        )
    return dict(
        vintage=index["vintage"],
        repo_id=repo_id,
        revision=revision or "main",
        n_features=n_features,
        features=features,
        readout_description=readout_description,
        sample_quickstart=sample_quickstart,
        bank_description=bank_description,
        latent_dim=outputs.get("latent_dim", architecture.get("latent_dim", 60)),
        modalities=", ".join(architecture.get("modalities") or ["waveform", "acg", "stpc"]),
        gmm_components=architecture.get("gmm_components", 25),
        knn_k=architecture.get("knn_k", 20),
        channel_model=context.get("source_model") or "int-brain-lab/ea-encoder-channel",
        training_units=training.get("training_units", "n/a"),
        model_id=index["model_id"],
    )


def _values_transformer_card(index: dict, repo_id: str, revision: str) -> dict:
    """Placeholder values for the channel-transformer card, read off its manifest.

    Reports the seed count rather than a fold count: this family's ensemble is one model per
    random seed, trained on the same split, not per-fold models trained on different splits.
    """
    config = index["config"]
    inputs = index["inputs"]
    artifacts = index.get("artifacts") or {}
    return dict(
        vintage=index["vintage"],
        region_map=config["region_map"],
        repo_id=repo_id,
        revision=revision or "main",
        n_seeds=len(artifacts.get("seeds") or []),
        n_features=len(inputs["features"]),
        n_classes=len(config["classes"]),
        position_column=inputs.get("position_column", "axial_um"),
        model_id=index["model_id"],
    )


# The values function a task gets; its prose is model_cards/<task>.md. A new family registers
# here rather than growing an if/elif, mirroring model_packaging.TASK_BUILDERS.
CARD_RENDERERS = {
    model_packaging.TASK_REGION_CLASSIFICATION: _values_classifier_card,
    model_packaging.TASK_SPATIAL_ENCODING: _values_encoder_card,
    model_packaging.TASK_UNIT_ENCODING: _values_unit_card,
    model_packaging.TASK_CHANNEL_TRANSFORMER: _values_transformer_card,
}


def write_card(path_model: Path, index: dict, repo_id: str, revision: str):
    """Render README.md and LICENSE into the model directory, per the manifest's task.

    The prose comes from ``model_cards/<task>.md``; this resolves the task's values function and
    hands its output to :func:`_render_card`.

    Raises:
        NotImplementedError: For a task with no registered card renderer. A card makes concrete,
            family-specific claims -- the classifier card quotes region accuracy and a class
            count, the encoder card the neighbour bank and the position->features inversion -- so
            a new family must supply its own template rather than borrow another's and misdescribe
            itself.
        FileNotFoundError: If the task is registered but its template file is missing.
    """
    task = index.get("task")
    renderer = CARD_RENDERERS.get(task)
    if renderer is None:
        raise NotImplementedError(
            f"no model card template for task {task!r}; a card states family-specific claims, so "
            f"add a renderer for {task!r} to CARD_RENDERERS before publishing it. "
            f"Known: {sorted(CARD_RENDERERS)}."
        )
    card = _render_card(task, renderer(index, repo_id, revision))
    path_model.joinpath("README.md").write_text(card)
    path_model.joinpath("LICENSE").write_text(LICENSE_TEXT)
    _logger.info("wrote README.md and LICENSE")


def _default_repo_id(task: str) -> str:
    """A placeholder repo id for the card when ``--repo-id`` is not given, per family.

    There is no single repo across families, so the card shows a visibly family-appropriate
    placeholder rather than a wrong default.
    """
    names = {
        model_packaging.TASK_REGION_CLASSIFICATION: "ea-decoder-channel-xgboost",
        model_packaging.TASK_SPATIAL_ENCODING: "ea-encoder-channel",
        model_packaging.TASK_UNIT_ENCODING: "ea-encoder-unit",
        model_packaging.TASK_CHANNEL_TRANSFORMER: "ea-decoder-channel-transformer",
    }
    return f"{model_packaging.DEFAULT_HF_ORG}/{names.get(task, 'ea-model')}"


def write_example_and_selftest(path_model: Path, index: dict, path_features: Path, n_channels: int):
    """Write the golden ``example/`` and self-test the freshly packaged model, per family.

    Each branch imports its own wrapper lazily so that packaging one family never loads the
    other's heavy dependency (xgboost vs torch); see the module-level import note.

    Raises:
        NotImplementedError: For a task with no packaging path here.
    """
    task = index.get("task")
    if task == model_packaging.TASK_REGION_CLASSIFICATION:
        from ephysatlas.regionclassifier import RegionClassifier

        build_example(path_model, path_features, n_channels)
        RegionClassifier(path_model).selftest()
    elif task == model_packaging.TASK_SPATIAL_ENCODING:
        from ephysatlas.models.encoder_inpainting import SpatialEncoder

        build_encoder_example(path_model, index, path_features, n_channels)
        SpatialEncoder(path_model, index=index).selftest()
    elif task == model_packaging.TASK_UNIT_ENCODING:
        from ephysatlas.models.unit_encoder import UnitEncoder

        # Positions and synthetic units: no feature table is needed for this family.
        build_unit_example(path_model, index, n_channels)
        UnitEncoder(path_model, index=index).selftest()
    elif task == model_packaging.TASK_CHANNEL_TRANSFORMER:
        from ephysatlas.models.probe_transformer import ProbeTransformerClassifier

        build_transformer_example(path_model, index, path_features, n_channels)
        ProbeTransformerClassifier(path_model, index=index).selftest()
    else:
        raise NotImplementedError(
            f"no packaging path for task {task!r}; add one before publishing this family."
        )
    _logger.info("selftest passed against the freshly written golden file")


def read_index(path_model: Path, method: str = None) -> dict:
    """Read a model directory's manifest -- the single source of truth publishing packages.

    Every training script (and the repackage tool) now writes ``ephysatlas_model.json`` directly,
    so publishing reads it rather than rebuilding it from a ``meta.yaml`` scaffold. A directory with
    no manifest is not a publishable model.

    Args:
        path_model (Path): The local model directory.
        method (str, optional): Unused; kept for call-site compatibility. The manifest's ``method``
            was recorded when it was written.

    Returns:
        dict: The parsed manifest.

    Raises:
        FileNotFoundError: If the directory holds no manifest.
    """
    path_model = Path(path_model)
    index = model_registry.read_manifest(path_model)
    if index is None:
        raise FileNotFoundError(
            f"{path_model} is not a publishable model directory: no "
            f"{model_registry.MODEL_MANIFEST_FILE}. Train it with a training script (or "
            f"repackage it) so the manifest is written."
        )
    return index


# Families whose example is built from positions or synthetic inputs: no feature table needed.
_SELF_CONTAINED_EXAMPLES = (model_packaging.TASK_UNIT_ENCODING,)


def package_model(
    path_model: Path,
    *,
    repo_id: str = None,
    revision: str = None,
    features: Path = None,
    n_examples: int = 500,
) -> dict:
    """Package a trained model directory for publication, offline: card, golden example, checksums.

    Args:
        path_model (Path): Model directory holding its weights and ``ephysatlas_model.json``.
        repo_id (str, optional): Target Hugging Face repo, shown in the card's quickstart. A
            family-appropriate placeholder when omitted.
        revision (str, optional): Tag the model will be published under, shown in the card.
        features (Path, optional): An ``agg_full`` features directory to draw the golden example
            from. Required for the region classifier and the spatial encoder; the unit model builds
            its example from atlas positions and synthetic units instead.
        n_examples (int, optional): Size of the golden example.

    Returns:
        dict: The manifest.

    Raises:
        FileNotFoundError: If the directory has no manifest, or an artifact it names is missing.
    """
    path_model = Path(path_model)
    index = read_index(path_model)
    task = index.get("task")
    # Fail here rather than shipping a repository that looks complete and only breaks when a
    # stranger loads it.
    model_packaging.validate_artifacts(path_model, index)
    write_card(path_model, index, repo_id or _default_repo_id(task), revision)
    if features is not None or task in _SELF_CONTAINED_EXAMPLES:
        write_example_and_selftest(path_model, index, features, n_examples)
    else:
        _logger.warning("no features directory given: no example/ or golden file written")
    # Last, so the digests cover the manifest, split.json and the golden example. The card and the
    # licence are deliberately *not* covered (DEFAULT_CHECKSUM_IGNORE): a repository owner editing
    # README.md through the Hub UI must not break load_pretrained for every user.
    model_packaging.write_checksums(path_model)
    model_registry.verify_checksums(path_model, missing_ok=False)
    _logger.info(f"packaged model at {path_model}")
    for p in sorted(path_model.rglob("*")):
        if p.is_file() and not model_packaging._is_ignored(
            p.relative_to(path_model).as_posix(), model_packaging.DEFAULT_UPLOAD_IGNORE
        ):
            _logger.info(f"   {p.relative_to(path_model).as_posix()} ({p.stat().st_size / 1e6:.2f} MB)")
    return index


def publish_model(
    path_model: Path,
    *,
    repo_id: str,
    revision: str = None,
    token: str = None,
    message: str = None,
):
    """Upload a packaged model directory to the Hugging Face Hub, tagged ``revision``.

    A new repository is created private; an existing one keeps its visibility. ``main`` is made to
    mirror the release exactly -- files of a previous release that this one does not ship are
    deleted in the same commit -- so the vintage tag holds this release and nothing else.

    Refuses to upload a directory that does not verify locally: a corrupt publish is far more
    expensive to withdraw than to prevent, since a pushed tag is meant to be immutable.

    Args:
        path_model (Path): A directory packaged by :func:`package_model`.
        repo_id (str): Target repository, ``owner/name``.
        revision (str, optional): Vintage tag to create on the pushed commit.
        token (str, optional): Write-scoped token; defaults to ``HF_TOKEN`` or the cached login.
        message (str, optional): Commit message.
    """
    path_model = Path(path_model)
    model_registry.verify_checksums(path_model, missing_ok=False)
    commit = model_packaging.upload_model(
        repo_id=repo_id,
        path_model=path_model,
        revision=revision,
        message=message or f"Publish {path_model.name}",
        token=token or os.environ.get("HF_TOKEN"),
        replace=True,
    )
    _logger.info(f"https://huggingface.co/{repo_id}" + (f" (tag {revision})" if revision else ""))
    return commit
