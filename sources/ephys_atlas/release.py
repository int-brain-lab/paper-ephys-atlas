"""Write a trained ephys-atlas model out as the publish-ready release layout.

These per-family writers serialise an already-trained model into the on-disk layout that
:mod:`ephysatlas.model_registry` (the public load path) reads back. The training scripts here in
``paper-ephys-atlas`` call them to finalise a run: the manifest and split come from
:mod:`ephys_atlas.model_packaging`, while the artifact-name constants (``ENCODER_*``) are read from
the installed public package, since the same names are used on load. ``torch`` is imported lazily
inside ``write_spatial_release`` so importing this module never pulls torch in.
"""

import hashlib
import json
import logging
from pathlib import Path

import iblutil.random
import numpy as np
import yaml
from ephysatlas import model_registry

from ephys_atlas import model_packaging

logger = logging.getLogger(__name__)


def _normalised_split(split_info: dict) -> dict:
    """Project a spatial-encoder split onto the published ``split.json`` contract.

    The trainer hands over the dict ``build_channels_plus_emptyvoxels_with_neighbors`` returns for
    its own bookkeeping: ``p_tr_names``/``p_va_names``/``p_te_names`` (pid strings) alongside
    ``p_tr_ids``/``p_va_ids``/``p_te_ids`` (integer probe indices local to that one run). Neither
    consumer of a split understands those keys -- ``figures/_release._held_out_pids`` looks for
    ``test_pids`` and ``ephysatlas.unit_level_encoder.data.split_probes_from_manifest`` for all
    three -- so normalising here, once, is what keeps a published spatial split usable. The
    run-local indices are dropped: they identify nothing a reader can resolve.

    Callers already holding the normalised keys (a published split, or the repackage path) pass
    straight through.

    Args:
        split_info (dict): Either the loader's ``p_*_names`` shape or the published
            ``train_pids``/``validation_pids``/``test_pids`` shape.

    Returns:
        dict: ``split_unit``, the three pid lists, and the canonical ``split_sha256`` that
        ``check_split_agreement`` compares on its fast path.
    """
    keys = (
        ("train_pids", "p_tr_names"),
        ("validation_pids", "p_va_names"),
        ("test_pids", "p_te_names"),
    )
    payload = {"split_unit": "probe_insertion_pid"}
    for published, internal in keys:
        values = split_info.get(published, split_info.get(internal, []))
        payload[published] = [str(pid) for pid in values]
    payload["split_sha256"] = model_packaging.split_digest(payload)
    return payload


def write_spatial_release(
    path_model,
    base_model,
    meta: dict,
    bank_xyz,
    bank_feat,
    bank_pid,
    *,
    conf_model=None,
    split_info: dict = None,
    method: str = "transformer",
) -> dict:
    """Write the publish-ready spatial-encoder layout into ``path_model``.

    Writes canonical filenames at the model-dir root: the weights, the neighbour bank the model
    needs at inference, and the manifest (the single source of truth). Context volumes
    (``agea_vol_pca.npy`` / ``merfish_vol_pca.npy``) are assumed already at the root, where the
    trainer's ``ContextAtlasManager`` writes them.

    The bank is the exact one the model trained against -- features clipped and standardised by
    ``build_channels_plus_emptyvoxels_with_neighbors`` -- written straight from the in-memory arrays
    so the shipped bank matches the weights. It is written before ``write_manifest`` so one manifest
    pass records it.

    Args:
        path_model (Path): Model-dir root to write into.
        base_model: The trained ``NeighborInpaintingModel``.
        meta (dict): UPPER_CASE training metadata the manifest is built from (``FEATURES`` plus the
            architecture / neighbourhood / context keys ``_blocks_spatial_encoding`` reads).
        bank_xyz (np.ndarray): ``[n_bank, 3]`` positions (metres) of the training bank channels.
        bank_feat (np.ndarray): ``[n_bank, n_features]`` **already-standardised** features of those
            channels (the collate's ``bank_feat``, standardised with the model's ``e_mean``/``e_std``).
        bank_pid (array-like): ``[n_bank]`` insertion id (pid string) per bank channel.
        conf_model (optional): The trained probe-confidence model, saved when given.
        split_info (dict, optional): Train/val/test split, written as ``split.json`` when given.
            Accepted in either the training loader's ``p_*_names`` shape or the published
            ``train_pids``/``validation_pids``/``test_pids`` shape; see
            :func:`_normalised_split`, which both are projected onto.
        method (str, optional): Semantic label recorded in the manifest. Defaults to
            ``"transformer"``, matching the published ``ea-encoder-channel``.

    Returns:
        dict: The manifest that was written.
    """
    # Lazy import: keeps the public package torch-free at import time (the segregation tripwire).
    import torch

    path_model = Path(path_model)
    path_model.mkdir(parents=True, exist_ok=True)
    features = list(meta["FEATURES"])

    # 1. Weights at the root: the wrapped form carries the constructor args so the loader can
    #    rebuild the module; the e_mean/e_std/ctx_mean/ctx_std buffers ride in the state dict.
    architecture = dict(
        f_ctx=int(meta["F_CTX"]),
        f_ephys=len(features),
        f_out=len(features),
        d_model=int(meta["D_MODEL"]),
        nhead=int(meta["NHEAD"]),
        depth=int(meta["DEPTH"]),
        drop=float(meta["DROP"]),
    )
    torch.save(
        {"model_state": base_model.state_dict(), "architecture": architecture},
        path_model.joinpath(model_registry.ENCODER_WEIGHTS_FILE),
    )
    if conf_model is not None:
        torch.save(
            {"model_state": conf_model.state_dict()},
            path_model.joinpath(model_registry.ENCODER_CONFIDENCE_FILE),
        )

    # 2. The split (which insertions were held out), normalised to the published contract.
    if split_info is not None:
        path_model.joinpath(model_packaging.MODEL_SPLIT_FILE).write_text(
            json.dumps(_normalised_split(split_info), indent=2) + "\n"
        )

    # 3. The neighbour bank the model predicts from, written verbatim from the already-standardised
    #    in-memory arrays -- exactly what the model drew neighbours from -- before the manifest.
    if len(bank_xyz) != len(bank_feat) or len(bank_xyz) != len(bank_pid):
        raise ValueError(
            f"bank arrays misaligned: xyz={len(bank_xyz)}, feat={len(bank_feat)}, "
            f"pid={len(bank_pid)} -- a bank recorded from mismatched inputs cannot be trusted"
        )
    np.savez_compressed(
        path_model.joinpath(model_registry.ENCODER_BANK_FILE),
        xyz=np.asarray(bank_xyz, dtype=np.float32),
        feat=np.asarray(bank_feat, dtype=np.float32),
        pid=np.asarray(bank_pid).astype(str),
    )

    # 4. The manifest: the single source of truth every loader reads.
    return model_packaging.write_manifest(
        path_model, meta, task=model_packaging.TASK_SPATIAL_ENCODING, method=method
    )


def write_unit_release(
    path_model: Path,
    meta: dict,
    *,
    split_manifest: dict = None,
    method: str = "gmm",
) -> dict:
    """Write the manifest (and ``split.json``) for a unit-encoder release.

    The two-stage trainers already wrote the four checkpoints at ``path_model`` root
    (``autoencoder.pt``, ``point_transformer_gmm.pt``, ``shared_latent_scaler.joblib``,
    ``unconditional_gmm_train_only.joblib``); this finalize step adds the manifest (the single
    source of truth) and the held-out split, from the in-memory ``meta`` dict.

    Args:
        path_model (Path): Model-dir root the trainers wrote into.
        meta (dict): UPPER_CASE training metadata (see ``_build_meta``) that
            ``_blocks_unit_encoding`` reads.
        split_manifest (dict, optional): ``{"train_pids", "validation_pids", "test_pids"}``,
            written as ``split.json`` when given so held-out status is checkable against the
            channel model (``_release.check_split_agreement``).
        method (str, optional): Semantic label recorded in the manifest. Defaults to ``"gmm"``,
            matching the published ``ea-encoder-unit``.

    Returns:
        dict: The manifest that was written.
    """
    path_model = Path(path_model)
    path_model.mkdir(parents=True, exist_ok=True)

    # split.json records the held-out insertions themselves, so check_split_agreement can compare
    # them against the channel model.
    if split_manifest is not None:
        path_model.joinpath(model_packaging.MODEL_SPLIT_FILE).write_text(
            json.dumps(split_manifest, indent=2) + "\n"
        )

    # write_manifest scans the root for the checkpoints actually present, so only the stages that
    # ran are recorded.
    index = model_packaging.write_manifest(
        path_model, meta, task=model_packaging.TASK_UNIT_ENCODING, method=method
    )
    logger.info(f"packaged unit encoder -> {path_model} (task={index.get('task')})")
    return index


def save_model(path_model, classifier, meta, subfolder="", identifier=None):
    """Save a region classifier to disk in ubj format with associated meta-data and a hash.

    The model is a set of files in a folder named after the meta-data 'VINTAGE' and 'REGION_MAP'
    fields, with the hash as suffix e.g. 2023_W41_Cosmos_dfd731f0.

    Weights-only, at every level: the model directory carries no ``meta.yaml``. The publication
    manifest (``ephysatlas_model.json``), written once by the training script via
    :func:`ephys_atlas.model_packaging.write_manifest`, is the single source of truth -- it lists
    the folds and supplies their ``model_class``, so neither the root nor a fold needs a
    ``meta.yaml``.

    ``MODEL_CLASS`` is stamped onto the ``meta`` dict here (the training script reads it back before
    calling ``write_manifest``); the manifest is the only on-disk record.

    Args:
        path_model (Path): Base path where the model will be saved.
        classifier: The classifier object to save.
        meta (dict): Metadata dictionary containing model information. ``MODEL_CLASS`` is stamped
            onto it in place.
        subfolder (str, optional): Optional level to add to the model path, for example 'FOLD01'
            will write to 2023_W41_Cosmos_dfd731f0/FOLD01/. Defaults to "".
        identifier (str, optional): Optional identifier for the model, defaults to an 8-character
            hexdigest of the meta data.

    Returns:
        Path: Path where the model was saved.
    """
    meta["MODEL_CLASS"] = (
        f"{classifier.__class__.__module__}.{classifier.__class__.__name__}"
    )
    if identifier is None:
        identifier = iblutil.random.name_from_hash(
            hashlib.md5(yaml.dump(meta).encode("utf-8"))
        )
    path_model = path_model.joinpath(
        f"{meta['VINTAGE']}_{meta['REGION_MAP']}_{identifier}", subfolder
    )
    path_model.mkdir(exist_ok=True, parents=True)
    classifier.save_model(path_model.joinpath("model.ubj"))
    return path_model
