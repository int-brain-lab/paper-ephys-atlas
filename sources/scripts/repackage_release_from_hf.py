"""Repackage the upstream *combined* Ephys Atlas release into the per-family format.

The paper-figure scripts load their models through :func:`ephysatlas.load_pretrained`, which
expects a per-family repository carrying an ``ephysatlas_model.json`` manifest. The published
release ``AlonSaguy/ephys-atlas-models`` (tag ``2026_W26``) predates that format: it is a single
*combined* repo (``models/channel/`` + ``models/unit/``) whose manifest is ``metadata.json``, so
``load_pretrained`` cannot read it as-is (``SpatialEncoder``/``UnitEncoder`` raise without their
manifest).

This tool bridges the two for the channel-level model. It downloads the combined release and emits
a **local** directory in the per-family format:

    <out-root>/ea-encoder-channel/   # channel-level interpolation model (spatial encoder)

The release's unit-level model predates the current unit-level model (a hierarchical mixture), which
``UnitEncoder`` loads, so it is not re-wrapped. New vintages are trained and published directly by
``scripts/run_channel_model.py`` and ``scripts/run_unit_model.py``; this tool only re-wraps the
historical combined release.

It reconstructs a training-style metadata dict from the release's own ``config.json`` /
``features.json`` and hands it straight to the *real*
:func:`ephys_atlas.model_packaging.write_manifest` -- so the synthesized
``ephysatlas_model.json`` is correct by construction, identical in shape to what the training
pipeline writes, and the output is meta-free (no ``meta.yaml`` scaffold). Checksums are written
last.

``load_pretrained("<out-root>/ea-encoder-channel")`` then loads the model. Once verified locally,
the same directory uploads to ``int-brain-lab/ea-encoder-channel`` with
``scripts/publish_model_to_hf.py --upload`` (or the ``--upload`` flag here).

Usage::

    # download + repackage locally (no token needed for a public source repo)
    python sources/scripts/repackage_release_from_hf.py --out-root <results-dir>/ea_release

Design note: two departures from ``publish_model_to_hf.py``. That script packages from a *training
output* directory (it already has a manifest + live feature data); this one re-wraps an
*existing release*, so it synthesizes the metadata dict and copies weights out of the combined repo.
The neighbour bank a channel ``predict`` needs is not in the release and needs the ``agg_full``
feature table to rebuild -- see ``--features``; ``channel_interpolation`` does not need it.
"""

# %%
import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

from ephys_atlas import model_packaging
from ephysatlas import model_registry

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")
_logger = logging.getLogger("repackage_release_from_hf")

# The public source release, and the tag that pins the W26 vintage.
DEFAULT_SOURCE_REPO = "AlonSaguy/ephys-atlas-models"
DEFAULT_REVISION = "2026_W26"

# Per-family output directory names. write_manifest records `model_id = <dir name>`, so these
# double as the model ids and mirror the intended Hub repo names (int-brain-lab/<name>).
CHANNEL_DIR_NAME = "ea-encoder-channel"


# %%
# ----------------------------------------------------------------------------------------------
# Pure manifest-synthesis helpers (no I/O -- unit-tested directly).
# ----------------------------------------------------------------------------------------------
def build_channel_meta(config: dict, features: list, vintage: str, model_version: str) -> dict:
    """Reconstruct the metadata dict a spatial-encoder publish would have carried.

    Maps the release's ``config.json`` onto the ``UPPER_CASE`` keys
    :func:`model_packaging.write_manifest` / :func:`_blocks_spatial_encoding` read. The
    architecture hints are advisory: the loader re-derives ``f_ctx``/``f_ephys`` from the
    checkpoint's normalisation buffers, so a wrong hint here cannot corrupt a load.

    Args:
        config (dict): The release ``config.json`` (expects a ``channel_level`` block).
        features (list): Ordered ephys feature names (from the release ``features.json``); this is
            the model's *output* list, and its order is hashed into the manifest.
        vintage (str): Feature release the model was trained on, e.g. ``"2026_W26"``.
        model_version (str): Version (``X.Y.Z``) to publish the restaged model under.

    Returns:
        dict: An ``UPPER_CASE`` metadata dict, ready to hand to ``write_manifest``.
    """
    channel = config.get("channel_level") or {}
    arch = channel.get("architecture") or {}
    neighbors = channel.get("neighbors") or {}
    training = channel.get("training") or {}
    context = config.get("context") or {}
    n_cell = int(context.get("n_cell_pcs", 50))
    n_gene = int(context.get("n_gene_pcs", 50))
    return {
        # The bare class name is what MODEL_CLASS_TASKS keys on for this family.
        "MODEL_CLASS": "NeighborInpaintingModel",
        "MODEL_VERSION": str(model_version),
        "DATA_VINTAGE": str(vintage),
        "FEATURES": [str(f) for f in features],
        # Context feature dimension = cell PCs + gene PCs (advisory; buffers are authoritative).
        "F_CTX": n_cell + n_gene,
        "D_MODEL": int(arch.get("d_model", 256)),
        "NHEAD": int(arch.get("nhead", 8)),
        "DEPTH": int(arch.get("depth", 2)),
        "DROP": float(arch.get("drop", 0.1)),
        "RADIUS_UM": float(neighbors.get("radius_um", 600.0)),
        "M_MAX": int(neighbors.get("m_max", 64)),
        "N_CELL_PCS": n_cell,
        "N_GENE_PCS": n_gene,
        "RANDOM_SEED": int(training.get("seed", 0)),
    }


# %%
# ----------------------------------------------------------------------------------------------
# I/O: download + per-family staging.
# ----------------------------------------------------------------------------------------------
def _read_json(path: Path) -> dict:
    """Read a JSON file into a dict."""
    import json

    return json.loads(Path(path).read_text())


def _copy_into(src: Path, dst_dir: Path, dst_name: str = None) -> Path:
    """Copy ``src`` into ``dst_dir`` (optionally renaming), returning the destination path."""
    src = Path(src)
    dst = Path(dst_dir).joinpath(dst_name or src.name)
    shutil.copy2(src, dst)
    _logger.info(f"   copied {src.name} -> {dst.relative_to(dst_dir.parent)}")
    return dst


def download_release(revision: str, dst: Path, source_repo: str) -> Path:
    """Download the channel-level part of the combined release into ``dst`` (Xet disabled).

    Xet (HF's large-file transport) is unreliable in some sandboxes; disabling it routes every
    file through ``huggingface.co`` directly, which is slower but robust.

    Args:
        revision (str): Source tag/branch.
        dst (Path): Local directory to populate.
        source_repo (str): Source HF repo id.

    Returns:
        Path: ``dst``.
    """
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    from huggingface_hub import snapshot_download

    allow = [
        "*.json", "README.md", ".gitattributes",
        "models/channel/*",
        "context/*.npy", "preprocessing/*.npz", "results/**",
    ]
    _logger.info(f"downloading {source_repo}@{revision} -> {dst}")
    snapshot_download(
        source_repo, repo_type="model", revision=revision,
        local_dir=str(dst), allow_patterns=allow, max_workers=3,
    )
    return Path(dst)


def _finalize(out_dir: Path, meta: dict, method: str) -> dict:
    """Write the manifest, validate artifacts, and checksum -- in that order.

    The reconstructed ``meta`` dict is handed straight to :func:`model_packaging.write_manifest`, the
    same assembler a from-scratch publish uses -- so the repackaged output is a meta-free release
    (the manifest is the single source of truth), identical in shape to a training-script output. No
    ``meta.yaml`` is written to disk.

    Args:
        out_dir (Path): The staged per-family directory (weights already copied in).
        meta (dict): The reconstructed UPPER_CASE metadata dict (see the ``build_*_meta`` helpers).
        method (str): Semantic method label recorded in the manifest.

    Returns:
        dict: The written manifest (``ephysatlas_model.json``).
    """
    # write_manifest scans the artifacts on disk and writes the manifest from the in-memory meta
    # dict -- no meta.yaml round trip, so the output carries only the manifest.
    index = model_packaging.write_manifest(out_dir, meta, method=method)
    model_packaging.validate_artifacts(out_dir, index)
    # Checksums last, so they cover the manifest too.
    model_packaging.write_checksums(out_dir)
    model_registry.verify_checksums(out_dir, missing_ok=False)
    _logger.info(f"packaged {out_dir.name}: task={index.get('task')} model_class={index.get('model_class')}")
    return index


def stage_channel(src: Path, out_root: Path, vintage: str, model_version: str) -> Path:
    """Emit the channel spatial-encoder directory in the per-family format.

    Copies the weights, confidence model and context volumes to the directory root (where the
    wrappers expect bare filenames), reconstructs the metadata dict from the release config, and
    finalizes. The neighbour bank is *not* built here (it needs feature data);
    ``channel_interpolation`` does not require it, and ``predict``-based figures build it separately.

    Returns:
        Path: The staged directory.
    """
    src = Path(src)
    out = Path(out_root).joinpath(CHANNEL_DIR_NAME)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    _logger.info(f"staging channel encoder -> {out}")

    _copy_into(src.joinpath("models/channel/spatial_encoder.pt"), out, model_registry.ENCODER_WEIGHTS_FILE)
    confidence = src.joinpath("models/channel/confidence_model.pt")
    if confidence.exists():
        _copy_into(confidence, out, model_registry.ENCODER_CONFIDENCE_FILE)
    # Context volumes live at the model-dir root (the per-family format, consistent with the
    # training/publish pipeline). Both the wrapper's predict() and the figures find them via the
    # manifest -- SpatialEncoder.context_dir -- so no `context/` subdir copy is needed.
    for name in model_registry.ENCODER_CONTEXT_FILES:
        _copy_into(src.joinpath("context", name), out, name)
    _copy_into(src.joinpath("split.json"), out, model_packaging.MODEL_SPLIT_FILE)

    config = _read_json(src.joinpath("config.json"))
    features = _read_json(src.joinpath("features.json"))["features"]
    meta = build_channel_meta(config, features, vintage, model_version)
    _finalize(out, meta, method="transformer")
    return out


def _load_portable(path: Path):
    """``torch.load`` a checkpoint that may pickle ``WindowsPath`` objects, on any OS."""
    import pathlib

    import torch

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except NotImplementedError:
        # A pickled WindowsPath cannot be instantiated on Linux/macOS: read it as a PosixPath.
        original = pathlib.WindowsPath
        pathlib.WindowsPath = pathlib.PosixPath
        try:
            return torch.load(path, map_location="cpu", weights_only=False)
        finally:
            pathlib.WindowsPath = original


# %%
def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-root", type=Path, required=True, help="where the per-family dirs are written")
    parser.add_argument("--source-repo", default=DEFAULT_SOURCE_REPO, help="combined-release HF repo id")
    parser.add_argument("--revision", default=DEFAULT_REVISION, help="source tag/branch to pin")
    parser.add_argument("--model-version", required=True, help="version (X.Y.Z) of the restaged model")
    parser.add_argument("--download-dir", type=Path, default=None,
                        help="where the source snapshot lives; default <out-root>/_source")
    parser.add_argument("--skip-download", action="store_true",
                        help="reuse an existing snapshot in --download-dir instead of fetching")
    args = parser.parse_args(argv)

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    download_dir = (args.download_dir or out_root.joinpath("_source")).resolve()

    if not args.skip_download:
        download_release(args.revision, download_dir, args.source_repo)

    stage_channel(download_dir, out_root, args.revision, args.model_version)

    _logger.info(f"done. load with: load_pretrained('{out_root.joinpath(CHANNEL_DIR_NAME)}')")
    return 0


if __name__ == "__main__":
    sys.exit(main())
