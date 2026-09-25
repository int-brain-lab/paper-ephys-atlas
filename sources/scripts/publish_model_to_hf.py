"""Package a trained region-classifier directory for the Hugging Face Hub.

Takes a local model directory produced by :func:`ephys_atlas.release.save_model`
and makes it self-describing and self-testing:

1. ``ephysatlas_model.json`` -- the manifest (row identity, features, classes + acronyms,
   fold layout, what ``predict`` returns, training-time environment).
2. ``README.md`` -- Hugging Face model card with YAML frontmatter, rendered from
   ``model_cards/<task>.md`` beside this script.
3. ``LICENSE`` -- CC-BY-4.0 notice.
4. ``example/features_sample.parquet`` + ``example/expected_predictions.parquet`` -- a small
   real sample and its golden output, so ``RegionClassifier.selftest()`` can detect drift.

Packaging is always safe to run. Uploading is opt-in and requires ``--upload`` plus a
write-scoped token in ``HF_TOKEN``; without both, this script only writes local files.
Uploads are **always private** -- make the repo public in the Hub UI once reviewed. `predictions.pqt` is never published.

Usage::

    # 1. package locally and self-test -- no network, no token
    python scripts/publish_model_to_hf.py --model-dir <dir> --features <agg_full dir>

    # 2. upload to a PRIVATE repo, pushing main and tagging the vintage
    HF_TOKEN=... python scripts/publish_model_to_hf.py --model-dir <dir> \\
        --features <agg_full dir> --method xgboost \\
        --repo-id int-brain-lab/ea-decoder-channel-xgboost --revision 2026_W32 --upload

The repo is created private; make it public in the Hugging Face web UI once reviewed.
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.data
import numpy as np
from ephys_atlas import model_packaging
from ephysatlas import model_registry

# RegionClassifier (and, for the encoder, SpatialEncoder) are imported lazily inside the
# functions that use them. RegionClassifier pulls xgboost and SpatialEncoder pulls torch; on
# macOS arm64 the two segfault if loaded into one process, and a single publish run only ever
# touches one family. Keeping both imports out of module scope means an encoder run never loads
# xgboost and a classifier run never loads torch.

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")
_logger = logging.getLogger("publish_model_to_hf")

LICENSE_TEXT = """Creative Commons Attribution 4.0 International (CC-BY-4.0)

You are free to share and adapt this material for any purpose, including commercially,
provided you give appropriate credit.

Full licence text: https://creativecommons.org/licenses/by/4.0/legalcode
"""

# The three card templates live beside this script as one Markdown file per task, named for the
# task string verbatim. Keeping them as Markdown rather than Python string literals means the
# published prose can be read and diffed as the document it is. Resolved from ``__file__``, never
# the CWD: the tests import this module by path (importlib, with no package, so
# ``importlib.resources`` cannot work) and also run it as a subprocess from ``sources/``, so a
# CWD-relative path would resolve to two different places.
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
    import pandas as pd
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


def build_unit_example(path_model: Path, index: dict, arrays_dir: Path, n_units: int, seed: int = 0):
    """Write a small unit sample (waveform + ACG) plus the encoder's golden latents.

    The unit encoder's input is per-unit arrays, not a table, so the sample is an ``.npz`` of
    ``waveform``/``acg`` and the golden is ``expected_latents.npy``. Encode-only, so the golden
    reproduces offline -- no S3 fetch, no ONE -- which is what ``UnitEncoder.selftest`` checks.

    Args:
        path_model (Path): Model directory to write ``example/`` into.
        index (dict): The manifest.
        arrays_dir (Path): A prepared unit-arrays directory (``waveforms.npy``, ``acgs.npy``).
        n_units (int): Number of units to include.
        seed (int, optional): Sampling seed, so the sample is reproducible.

    Returns:
        Path: The ``example/`` directory.
    """
    from ephysatlas.models.unit_encoder import UnitEncoder

    arrays_dir = Path(arrays_dir)
    wav = np.load(arrays_dir.joinpath("waveforms.npy"), mmap_mode="r")
    acg = np.load(arrays_dir.joinpath("acgs.npy"), mmap_mode="r")
    rng = np.random.default_rng(seed)
    take = np.sort(rng.choice(wav.shape[0], size=min(n_units, wav.shape[0]), replace=False))
    waveform = np.asarray(wav[take], dtype=np.float32)
    acg_sample = np.asarray(acg[take], dtype=np.float32)

    example = path_model.joinpath("example")
    example.mkdir(parents=True, exist_ok=True)
    np.savez(example.joinpath("units_sample.npz"), waveform=waveform, acg=acg_sample)

    # Golden latents, produced by the very model being published.
    latents = UnitEncoder(path_model, index=index).encode(waveform, acg_sample)
    np.save(example.joinpath("expected_latents.npy"), latents)
    _logger.info(f"wrote example/ with {len(take)} units")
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
    artifacts = index.get("artifacts") or {}
    return dict(
        vintage=index["vintage"],
        repo_id=repo_id,
        revision=revision or "main",
        latent_dim=outputs.get("latent_dim", 32),
        ae=artifacts.get("autoencoder", model_registry.UNIT_AE_FILE),
        gmm=artifacts.get("pt_gmm", model_registry.UNIT_GMM_FILE),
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


def _write_example_and_selftest(path_model: Path, index: dict, path_features: Path, n_channels: int):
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

        build_unit_example(path_model, index, path_features, n_channels)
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


def _resolve_index(path_model: Path, method: str = None) -> dict:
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
            f"{model_registry.MODEL_MANIFEST_FILE}. Train it with a training/ script (or "
            f"repackage it) so the manifest is written."
        )
    return index


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=None, help="local model directory")
    parser.add_argument(
        "--features", type=Path, default=None, help="agg_full dir to build example/ from"
    )
    parser.add_argument("--n-example-channels", type=int, default=500)
    parser.add_argument(
        "--method",
        default=None,
        help="semantic label for the approach (xgboost, transformer, ridge, regionmean, gmm). "
        "Recorded in the manifest; distinct from model_class, which is the implementation.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="target Hugging Face repo, e.g. org/ephys-atlas-region-classifier. "
        "Required with --upload; otherwise only used in the model card's quickstart.",
    )
    parser.add_argument("--revision", default=None, help="branch/tag to publish under")
    parser.add_argument(
        "--upload",
        action="store_true",
        help="actually push to the hub (requires HF_TOKEN with write scope)",
    )
    args = parser.parse_args(argv)

    if args.model_dir is None:
        parser.error("--model-dir is required")
    path_model = args.model_dir.resolve()
    # Read the manifest the training script (or the repackage tool) wrote directly -- the single
    # source of truth. Every family now writes it at training time, so there is nothing left for
    # publish to build here; a directory without a manifest is not a publishable model.
    try:
        index = _resolve_index(path_model, method=args.method)
    except FileNotFoundError as err:
        parser.error(str(err))
    task = index.get("task")

    # Fail here rather than shipping a repository that looks complete and only breaks when a
    # stranger loads it.
    model_packaging.validate_artifacts(path_model, index)
    # Without a repo id the card still renders; the quickstart carries a visible placeholder
    # rather than a wrong default, since there is no single repo across model families.
    write_card(path_model, index, args.repo_id or _default_repo_id(task), args.revision)
    if args.features is not None:
        _write_example_and_selftest(path_model, index, args.features, args.n_example_channels)
    else:
        _logger.warning("--features not given: no example/ or golden file written")

    # Last, so the digests cover the manifest, split.json and the golden example. Anything
    # written after this point would ship unverified. The card and the licence are deliberately
    # *not* covered (DEFAULT_CHECKSUM_IGNORE): a repository owner editing README.md through the
    # Hub UI must not break load_pretrained for every user until checksums are regenerated.
    model_packaging.write_checksums(path_model)
    model_registry.verify_checksums(path_model, missing_ok=False)

    _logger.info(f"packaged model at {path_model}")
    for p in sorted(path_model.rglob("*")):
        if p.is_file():
            _logger.info(f"   {p.relative_to(path_model)} ({p.stat().st_size / 1e6:.2f} MB)")

    if not args.upload:
        _logger.info("packaging only. Re-run with --upload (and HF_TOKEN set) to publish.")
        return 0

    token = os.environ.get("HF_TOKEN")
    if not token:
        _logger.error("--upload given but HF_TOKEN is not set; refusing to publish")
        return 1
    if not args.repo_id:
        _logger.error("--upload requires --repo-id; refusing to guess a destination")
        return 1
    # Never upload a release that already fails locally: a corrupt publish is far more
    # expensive to withdraw than to prevent, since a pushed tag is meant to be immutable.
    model_registry.verify_checksums(path_model, missing_ok=False)
    model_packaging.upload_model(
        repo_id=args.repo_id,
        path_model=path_model,
        revision=args.revision,
        message=f"Publish {path_model.name}",
        token=token,
    )
    _logger.info(f"https://huggingface.co/{args.repo_id}")
    if args.revision:
        _logger.info(f"pinned revision: {args.revision} (tag on main)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
