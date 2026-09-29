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
import shutil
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
    consumer of a split understands those keys -- ``scripts/figures/_release._held_out_pids`` looks for
    ``test_pids`` and ``ephysatlas.unit_level_encoder.data.build_split`` for all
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
    # Provenance a reader can use: how the split was made and which insertions were left out.
    for extra in ("source", "seed", "excluded_pids"):
        if split_info.get(extra) is not None:
            payload[extra] = split_info[extra]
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
    conf_architecture: dict = None,
    split_info: dict = None,
    preprocessing_stats: dict = None,
    results: dict = None,
    training: dict = None,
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
        conf_architecture (dict, optional): The confidence model's constructor arguments
            (``f_ctx, f_e, d_model, nhead, depth, mlp_ratio, drop``), saved in its checkpoint so a
            user can rebuild it (``SpatialEncoder.load_confidence_model``).
        split_info (dict, optional): Train/val/test split, written as ``split.json`` when given.
            Accepted in either the training loader's ``p_*_names`` shape or the published
            ``train_pids``/``validation_pids``/``test_pids`` shape; see
            :func:`_normalised_split`, which both are projected onto.
        preprocessing_stats (dict, optional): The training-data statistics (``e_mean``, ``e_std``,
            ``ctx_mean``, ``ctx_std`` and the clipping thresholds ``rec_ephys_low_pctl`` /
            ``rec_ephys_high_pctl``), written to ``preprocessing/channel_stats.npz``.
        results (dict, optional): ``{name: json-able payload}`` evaluation summaries, each written
            to ``results/<name>.json`` (e.g. the held-out per-feature R2).
        training (dict, optional): Training bookkeeping stored in the weights file (best epoch,
            learning curves, hyperparameters).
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
        use_positions=bool(getattr(base_model, "use_positions", True)),
    )
    torch.save(
        {
            "format_version": 1,
            "model_state": base_model.state_dict(),
            "architecture": architecture,
            **({"training": training} if training else {}),
        },
        path_model.joinpath(model_registry.ENCODER_WEIGHTS_FILE),
    )
    if conf_model is not None:
        torch.save(
            {
                "format_version": 1,
                "model_state": conf_model.state_dict(),
                **({"architecture": dict(conf_architecture)} if conf_architecture else {}),
            },
            path_model.joinpath(model_registry.ENCODER_CONFIDENCE_FILE),
        )
    if preprocessing_stats is not None:
        write_preprocessing_stats(
            path_model.joinpath(model_registry.ENCODER_STATS_FILE),
            preprocessing_stats,
            features=features,
        )
    for name, payload in (results or {}).items():
        write_result(path_model, name, payload)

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


def write_preprocessing_stats(path: Path, stats: dict, *, features=None) -> Path:
    """Write training-data statistics as a compressed ``.npz`` (numpy arrays or scalars)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {key: np.asarray(value) for key, value in stats.items() if value is not None}
    if features is not None:
        arrays["features"] = np.asarray([str(f) for f in features], dtype="U")
    np.savez_compressed(path, **arrays)
    return path


def write_result(path_model: Path, name: str, payload: dict) -> Path:
    """Write one evaluation summary to ``results/<name>.json``, recorded by the manifest."""
    path = Path(path_model).joinpath("results", f"{name}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2) + "\n")
    return path


def _jsonable(value):
    """Convert numpy containers and scalars (and non-finite floats) to plain JSON."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _unit_split_payload(data) -> dict:
    """The probe split of a unit dataset, in both the unit and the channel ``split.json`` keys."""
    split = {}
    for name, code in (("train", 0), ("validation", 1), ("test", 2)):
        split[name] = sorted(np.unique(np.asarray(data.pids)[data.split == code]).astype(str).tolist())
    payload = {
        "split_unit": "probe_insertion_pid",
        "policy": (
            "Validation/test insertions follow the channel-level model's frozen split for the "
            "same vintage; unit-only insertions absent from it are assigned to train."
        ),
        "train_pids": split["train"],
        "validation_pids": split["validation"],
        "test_pids": split["test"],
    }
    payload["split_sha256"] = model_packaging.split_digest(payload)
    return payload


def unit_stats(bundle) -> dict:
    """The training-data statistics of a unit model: latent and context standardisation."""
    cfg = bundle.cfg
    latent = bundle.latent_scaler
    context_scaler = bundle.context_model.transform.scaler
    return {
        "latent_mean": np.asarray(latent.mean_, np.float32),
        "latent_scale": np.asarray(latent.scale_, np.float32),
        "context_mean": np.asarray(context_scaler.mean_, np.float32),
        "context_scale": np.asarray(context_scaler.scale_, np.float32),
        "component_mass_train": np.asarray(bundle.gmm.weights_, np.float32),
        "waveform_shape": np.asarray(cfg.waveform_shape, np.int64),
        "acg_shape": np.asarray(cfg.acg_shape, np.int64),
        "stpc_shape": np.asarray(cfg.stpc_shape, np.int64),
        "modality_latent_dim": np.asarray(cfg.modality_latent_dim, np.int64),
        "joint_latent_dim": np.asarray(cfg.latent_dim(), np.int64),
        "waveform_sampling_rate_hz": np.asarray(cfg.waveform_sampling_rate_hz, np.float64),
        "gmm_components": np.asarray(cfg.gmm_components, np.int64),
        "knn_k": np.asarray(cfg.knn_decoder_k, np.int64),
        "mirror_x_sign": np.asarray(cfg.mirror_x_sign, np.float32),
        "waveform_feature_names": np.asarray(bundle.knn_decoder.feature_names, dtype="U"),
    }


def write_unit_release(
    path_model: Path,
    bundle,
    *,
    context_dir: Path,
    results: dict = None,
    method: str = "gmm",
) -> dict:
    """Write the publish-ready release of a trained unit-level model into ``path_model``.

    Copies the fitted stages out of the training layout (``train_unit_model`` writes them under
    ``cfg.model_dir``) to their canonical names at the release root, with the released
    ``config.json`` (scientific settings only), the probe ``split.json``, the context volumes the
    model samples (copied from the channel release so the unit model is self-contained), the
    training-data statistics and the evaluation summaries, then writes the manifest.

    Args:
        path_model (Path): Release directory to write into.
        bundle: The trained ``UnitModelBundle`` (from ``train_unit_model`` or ``load_unit_model``
            with ``source="local"``), carrying its dataset.
        context_dir (Path): Directory holding the frozen ``agea_vol_pca.npy`` /
            ``merfish_vol_pca.npy`` the model was trained against.
        results (dict, optional): ``{name: json-able payload}`` written to ``results/<name>.json``.
        method (str, optional): Semantic label recorded in the manifest.

    Returns:
        dict: The manifest that was written.
    """
    import joblib
    import torch
    from ephysatlas.unit_level_encoder.pipeline import (
        compute_component_features,
        save_component_features,
    )
    from ephysatlas.unit_level_encoder.train import checkpoint_name

    path_model = Path(path_model)
    path_model.mkdir(parents=True, exist_ok=True)
    cfg = bundle.cfg
    root = Path(bundle.model_root)

    # 1. The fitted stages, from the training layout to canonical names at the release root.
    ae_payload = torch.load(
        root.joinpath("autoencoder", checkpoint_name(cfg)), map_location="cpu", weights_only=False
    )
    # Scientific config only, JSON-safe: a checkpoint pickling local (Windows) paths cannot be
    # loaded on another OS.
    ae_payload["config"] = cfg.to_release_dict()
    torch.save(ae_payload, path_model.joinpath(model_registry.UNIT_AE_FILE))
    joblib.dump(bundle.latent_scaler, path_model.joinpath(model_registry.UNIT_SCALER_FILE))
    joblib.dump(bundle.gmm, path_model.joinpath(model_registry.UNIT_GMM_FILE))
    for src, name in (
        (root.joinpath("gmm_k25_full", "global_gmm_summary.json"), "global_gmm_summary.json"),
        (
            root.joinpath("context_weights_k25", model_registry.UNIT_CONTEXT_TRANSFORM_FILE),
            model_registry.UNIT_CONTEXT_TRANSFORM_FILE,
        ),
        (
            root.joinpath("context_weights_k25", model_registry.UNIT_CONTEXT_WEIGHTS_FILE),
            model_registry.UNIT_CONTEXT_WEIGHTS_FILE,
        ),
        (root.joinpath("context_weights_k25", "conditioning_summary.json"), "conditioning_summary.json"),
    ):
        if not src.exists():
            raise FileNotFoundError(f"missing unit-model training artifact: {src}")
        shutil.copy2(src, path_model.joinpath(name))
    # The fit of the context-local readout key (penalty chosen on VAL), when the model has one.
    if root.joinpath("readout_summary.json").exists():
        shutil.copy2(root.joinpath("readout_summary.json"), path_model.joinpath("readout_summary.json"))
    bundle.knn_decoder.save_bank(path_model.joinpath(model_registry.UNIT_KNN_BANK_FILE))
    component_features = bundle.component_features
    if component_features is None:
        component_features = compute_component_features(bundle.gmm, bundle.knn_decoder, cfg)
    save_component_features(
        path_model.joinpath(model_registry.UNIT_COMPONENT_FEATURES_FILE),
        component_features,
        bundle.knn_decoder.feature_names,
        cfg,
    )
    path_model.joinpath(model_registry.UNIT_CONFIG_FILE).write_text(
        json.dumps(cfg.to_release_dict(), indent=2) + "\n"
    )

    # 2. The frozen context volumes, so predict() needs nothing outside this directory.
    for name in model_registry.ENCODER_CONTEXT_FILES:
        shutil.copy2(Path(context_dir).joinpath(name), path_model.joinpath(name))

    # 3. Split, statistics and evaluation summaries.
    if bundle.data is not None:
        path_model.joinpath(model_packaging.MODEL_SPLIT_FILE).write_text(
            json.dumps(_unit_split_payload(bundle.data), indent=2) + "\n"
        )
    write_preprocessing_stats(path_model.joinpath(model_registry.UNIT_STATS_FILE), unit_stats(bundle))
    for name, payload in (results or {}).items():
        write_result(path_model, name, payload)

    # 4. The manifest, the single source of truth every loader reads.
    meta = unit_meta(bundle)
    index = model_packaging.write_manifest(
        path_model, meta, task=model_packaging.TASK_UNIT_ENCODING, method=method
    )
    logger.info(f"packaged unit model -> {path_model} (task={index.get('task')})")
    return index


def unit_meta(bundle) -> dict:
    """The UPPER_CASE training metadata ``_blocks_unit_encoding`` reads, from a trained bundle."""
    cfg = bundle.cfg
    data = bundle.data
    training = {}
    if data is not None:
        for name, code in (("training", 0), ("validation", 1), ("testing", 2)):
            mask = data.split == code
            training[f"{name}_size"] = len(np.unique(np.asarray(data.pids)[mask]))
            training[f"{name}_units"] = int(mask.sum())
    return {
        "MODEL_CLASS": type(bundle.autoencoder).__name__,
        "VINTAGE": cfg.vintage,
        "RANDOM_SEED": int(cfg.seed),
        "FEATURES": list(bundle.knn_decoder.feature_names),
        "MODALITIES": list(cfg.active_modalities()),
        "MODALITY_LATENT_DIM": int(cfg.modality_latent_dim),
        "LATENT_DIM": int(cfg.latent_dim()),
        "GMM_COMPONENTS": int(bundle.gmm.n_components),
        "GMM_COVARIANCE_TYPE": str(bundle.gmm.covariance_type),
        "KNN_K": int(bundle.knn_decoder.k),
        "N_CELL_PCS": int(cfg.n_cell_pcs),
        "N_GENE_PCS": int(cfg.n_gene_pcs),
        "PROJECT": cfg.project,
        "CHANNEL_MODEL": str(cfg.channel_model),
        "PREPROCESSING": {
            "waveforms": "per-unit max-abs normalized, 20 channels centred on the peak channel",
            "stats_file": model_registry.UNIT_STATS_FILE,
            "mirror_x_to_single_hemisphere": bool(cfg.mirror_x_to_single_hemisphere),
            "mirror_x_sign": float(cfg.mirror_x_sign),
        },
        "TRAINING": training,
        **_unit_readout_meta(bundle),
    }


def _unit_readout_meta(bundle) -> dict:
    """``READOUT``: the settings of the context-local member readout, when the model has one."""
    cfg = bundle.cfg
    knn = bundle.knn_decoder
    if not getattr(knn, "has_context_readout", False):
        return {}
    return {
        "READOUT": {
            "method": "context_local_members",
            "description": (
                "the molecular context sets the mixture weights gamma_k(x) and selects which "
                "training exemplars represent each component: its members nearest to x in a "
                "context key, shrunk toward all of its members -- further as the key leaves the "
                "training data, and entirely without context"
            ),
            "key_dim": int(knn.key_coef.shape[0]),
            "key_ridge_alpha": float(knn.key_alpha),
            "neighbours": int(cfg.readout_neighbours),
            "shrinkage": float(cfg.readout_shrinkage),
            "off_data_quantile": cfg.readout_off_data_quantile,
            "absent_context": (
                "global member means" if knn.key_void is not None else "not handled"
            ),
        }
    }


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
