"""Train and publish, or try out, the channel-level interpolation model (the spatial encoder).

The channel-level model predicts the electrophysiological features expected at a recording
channel's position, from the molecular context there (MERFISH + AGEA PCA volumes) and the recorded
features of nearby channels on other insertions. Its source code lives in ``ibleatools``
(``ephysatlas.spatial_encoder``); this script is the user-facing driver.

Two modes:

``inference`` (default)
    Loads the published model from the Hugging Face Hub, checks it reproduces its shipped golden
    output (``selftest``), and predicts the features along a synthetic probe trajectory. Writes a
    table and a figure to ``RESULTS_DIR``. Needs no IBL account.

``train``
    Downloads the vintage's channel feature tables into ``DATA_DIR`` (needs ONE credentials for the
    IBL S3 bucket), trains the encoder and its probe-confidence model, evaluates them on the
    held-out insertions, and writes the publish-ready release to
    ``RESULTS_DIR/releases/ea-encoder-channel/<vintage>``: weights, context volumes, neighbour bank,
    training-data statistics, split, evaluation results, golden example (the expected output of
    ``selftest``), model card and ``ephysatlas_model.json``. The release is then pushed to
    ``int-brain-lab/ea-encoder-channel`` and tagged ``<vintage>`` (private repository; needs a write
    token, see below) unless ``--no-upload`` is given.

Usage::

    python scripts/run_channel_model.py                             # inference example
    python scripts/run_channel_model.py --mode train                # train, package and publish
    python scripts/run_channel_model.py --mode train --no-upload    # train and package locally

Before uploading, authenticate once with ``hf auth login`` (or set ``HF_TOKEN``) using a token with
write access to the ``int-brain-lab`` organisation. The repository is created private; make it
public in the Hub web UI once reviewed.
"""

# %%
import argparse
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")
_logger = logging.getLogger("run_channel_model")

# %% ---------------------------------------------------------------------------------------------
# User settings. Every one of them can also be given on the command line (see --help).
# ------------------------------------------------------------------------------------------------
MODE = "inference"  # "inference" or "train"
REPO_ID = "int-brain-lab/ea-encoder-channel"
VINTAGE = "2026_W42"  # feature release to train on
RELEASE_TAG = "0.0.1"  # Hub tag (model version, 0.0.1, ...) and release name of the model
# The split to train on (train_pids, validation_pids, test_pids; insertions the QC marks bad are
# left out by the data loader); None: a random split, or the --frozen-release's split.
SPLIT_MANIFEST = RESULTS_DIR / "releases" / "splits" / f"split_{RELEASE_TAG}.json"
UPLOAD = True  # train mode: push the packaged release to REPO_ID, tagged RELEASE_TAG (--no-upload: local only)
DEVICE = None  # None: auto-detect (cuda, mps, cpu)

# Everything downloaded goes under DATA_DIR, everything produced under RESULTS_DIR. Both default to
# ~/ephys-atlas/{data,results}, outside this repository (see ephys_atlas.paths).
data_dir = DATA_DIR
results_dir = RESULTS_DIR


@dataclass
class TrainConfig:
    """Hyperparameters of the released channel-level model."""

    project: str = "ea_active"
    agg: str = "agg_full"

    n_cell_pcs: int = 50
    n_gene_pcs: int = 50

    radius_um: int = 500
    m_max: int = 8
    batch_size_train: int = 1024
    batch_size_eval: int = 1024

    d_model: int = 128
    nhead: int = 8
    depth: int = 2
    drop: float = 0.15
    # Feed the query and neighbour positions to the network. Off: they did not improve the
    # held-out scores (space still enters through the context and the choice of neighbours).
    use_positions: bool = False
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-2
    lambda_ctr: float = 0.1
    pos_radius_um: int = 500
    patience: int = 5

    conf_epochs: int = 50
    conf_batch_size: int = 16
    conf_samples_per_probe: int = 8

    # How the published model predicts (SpatialEncoder.predict): the context interpolated between the
    # voxels of its grid, and the mean over random neighbour sets, as in training.
    trilinear_context: bool = True
    neighbour_draws: int = 4

    seed: int = 0


# %% ---------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------
def _neighbor_handles(train_loader) -> dict:
    """The train-split neighbour bank the collate function draws from."""
    collate = train_loader.collate_fn
    return {
        "bank_xyz": collate.bank_xyz,
        "bank_feat": collate.bank_feat,
        "bank_pid": collate.bank_pid,
        "nn_bank": collate.nn,
        "radius_um": int(getattr(collate, "radius_um", round(collate.r_m * 1e6))),
        "m_max": int(getattr(collate, "m_max", collate.M)),
    }


def _frozen_split(frozen_release: str, revision: str):
    """Split and context volumes of an already-published release, to retrain it reproducibly."""
    from ephysatlas import load_pretrained

    released = load_pretrained(frozen_release, revision=revision)
    return released.split(), released.context_dir


def held_out_channels(loader, e_mean, e_std) -> tuple:
    """``(xyz, y)`` of the recorded channels of a test loader, in metres and feature units (clipped
    as in training)."""
    xyz, y = [], []
    for ctx_q, p_q, _, _, _, has, y_std, *_ in loader:
        keep = has.bool()
        xyz.append(p_q[keep].cpu().numpy())
        y.append((y_std[keep].cpu() * e_std.cpu() + e_mean.cpu()).numpy())
    return np.concatenate(xyz), np.concatenate(y)


def r2_per_feature(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """R2 of each feature over all the channels."""
    ss_res = np.nansum((y - pred) ** 2, axis=0)
    ss_tot = np.nansum((y - np.nanmean(y, axis=0)) ** 2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def train(
    vintage: str,
    device,
    cfg: TrainConfig,
    *,
    frozen_release: str = None,
    frozen_revision: str = None,
    release_tag: str = None,
    split_manifest_path: Path = None,
) -> Path:
    """Train the channel-level model from scratch and write its publish-ready release directory.

    Args:
        vintage (str): Feature release to train on, e.g. ``"2026_W39"``.
        device: torch device.
        cfg (TrainConfig): Hyperparameters.
        frozen_release (str, optional): A published release (Hub repo id or local directory)
            whose probe split and context PCA volumes are reused instead of being regenerated --
            retraining then stays compatible with the unit-level model built on it.
        frozen_revision (str, optional): Hub tag of ``frozen_release``; defaults to ``vintage``.
        release_tag (str, optional): Hub tag and release directory name of the new model;
            defaults to ``vintage`` (a model retrained on the same features gets a new tag).
        split_manifest_path (Path, optional): JSON with ``train_pids``, ``validation_pids`` and
            ``test_pids`` (and optional provenance: ``source``, ``seed``), used instead of a
            random split or the frozen release's split (whose context volumes are still reused).

    Returns:
        Path: The release directory.
    """
    import shutil

    import torch
    from ephys_atlas.release import write_spatial_release
    from ephysatlas import model_registry
    from ephysatlas.fixtures import pid_qc_filter
    from ephysatlas.models.encoder_inpainting import SpatialEncoder
    from ephysatlas.spatial_encoder.model import (
        NeighborInpaintingModel,
        ProbeConfidenceTrainConfig,
        ProbeSequenceConfidenceTransformer,
        build_probe_confidence_datasets,
        evaluate_probe_confidence_model,
        evaluate_r2_per_feature,
        train_hybrid,
        train_probe_confidence_model,
    )
    from ephysatlas.spatial_encoder.utils import (
        FEATURE_GROUPS,
        FEATURE_LIST,
        AtlasPCAConfig,
        ContextAtlasManager,
        LoadInsertionData,
        build_channels_plus_emptyvoxels_with_neighbors,
    )
    from one.api import ONE

    start = time.time()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    release_tag = release_tag or vintage
    path_model = results_dir.joinpath("releases", REPO_ID.split("/")[-1], f"{release_tag}_encoder")
    if path_model.exists():
        shutil.rmtree(path_model)
    path_model.mkdir(parents=True)
    # Early-stopping checkpoints carry optimizer state: training scratch, kept out of the release.
    run_dir = results_dir.joinpath("training_runs", "channel_model", release_tag)
    run_dir.mkdir(parents=True, exist_ok=True)
    _logger.info(f"training {vintage} on {device}; release -> {path_model}")

    # ----- context volumes: fitted afresh for a new vintage, or reused from its release -----
    split_manifest = None
    ctx_cfg = AtlasPCAConfig(n_cell_pcs=cfg.n_cell_pcs, n_gene_pcs=cfg.n_gene_pcs)
    if frozen_release:
        split_manifest, context_dir = _frozen_split(frozen_release, frozen_revision or vintage)
        for name in model_registry.ENCODER_CONTEXT_FILES:
            shutil.copy2(Path(context_dir).joinpath(name), path_model.joinpath(name))
    if split_manifest_path is not None:
        split_manifest = json.loads(Path(split_manifest_path).read_text())
    ctx_manager = ContextAtlasManager(
        ctx_cfg, regenerate_context=not frozen_release, output_dir=path_model
    )

    # ----- data: the vintage's denoised channel features, downloaded into data_dir -----
    pid_names, ephys, probe_positions, _ = LoadInsertionData(
        project=cfg.project, agg=cfg.agg, VINTAGE=vintage, path_data=data_dir
    )
    pid_names = [str(x) for x in pid_names]
    (
        train_loader,
        _,
        val_loader,
        test_loader,
        e_mean,
        e_std,
        ctx_mean,
        ctx_std,
        split_info,
        preprocessing_stats,
    ) = build_channels_plus_emptyvoxels_with_neighbors(
        ctx_manager,
        ephys,
        probe_positions,
        RADIUS_UM=cfg.radius_um,
        M_MAX=cfg.m_max,
        pid_names=pid_names,
        batch_size_train=cfg.batch_size_train,
        batch_size_eval=cfg.batch_size_eval,
        seed=cfg.seed,
        split_manifest=split_manifest,
        return_preprocessing_stats=True,
    )
    f_ctx, f_e = int(ctx_mean.numel()), int(e_mean.numel())
    _logger.info(
        f"f_ctx={f_ctx} f_e={f_e}; insertions train={len(split_info['p_tr_names'])} "
        f"val={len(split_info['p_va_names'])} test={len(split_info['p_te_names'])}"
    )

    # ----- the interpolation model -----
    base_model = NeighborInpaintingModel(
        f_ctx=f_ctx,
        f_ephys=f_e,
        f_out=f_e,
        e_mean=e_mean,
        e_std=e_std,
        ctx_mean=ctx_mean,
        ctx_std=ctx_std,
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        depth=cfg.depth,
        drop=cfg.drop,
        use_positions=cfg.use_positions,
    ).to(device)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    base_model, base_meters, best_epoch, best_value = train_hybrid(
        base_model,
        train_loader,
        val_loader,
        optimizer,
        epochs=cfg.epochs,
        device=device,
        lambda_sup=1.0,
        lambda_ctr=cfg.lambda_ctr,
        pos_radius_um=cfg.pos_radius_um,
        patience=cfg.patience,
        checkpoint_path=str(run_dir.joinpath("base_model_best.pt")),
    )
    _logger.info(f"[base] best_epoch={best_epoch} best_value={best_value}")

    # ----- the probe-confidence model -----
    conf_cfg = ProbeConfidenceTrainConfig(
        epochs=cfg.conf_epochs,
        batch_size=cfg.conf_batch_size,
        samples_per_probe=cfg.conf_samples_per_probe,
        seed=cfg.seed,
    )
    conf_architecture = dict(
        f_ctx=f_ctx,
        f_e=f_e,
        d_model=conf_cfg.d_model,
        nhead=conf_cfg.nhead,
        depth=conf_cfg.depth,
        mlp_ratio=conf_cfg.mlp_ratio,
        drop=conf_cfg.drop,
    )
    conf_model = ProbeSequenceConfidenceTransformer(**conf_architecture).to(device)
    handles = _neighbor_handles(train_loader)
    train_conf_ds, val_conf_ds, conf_ds_info = build_probe_confidence_datasets(
        one=ONE(),
        pid_names=pid_names,
        ctx_manager=ctx_manager,
        ephys=ephys,
        probe_positions=probe_positions,
        split_info=split_info,
        base_model=base_model.to(device),
        cfg=conf_cfg,
        handles=handles,
    )
    _logger.info(f"[confidence dataset] {conf_ds_info}")
    conf_model, conf_info, _ = train_probe_confidence_model(
        conf_model,
        train_ds=train_conf_ds,
        val_ds=val_conf_ds,
        device=device,
        f_ctx=f_ctx,
        f_e=f_e,
        cfg=conf_cfg,
        checkpoint_path=str(run_dir.joinpath("probe_confidence_best.pt")),
    )

    # ----- evaluation on the held-out insertions -----
    r2 = evaluate_r2_per_feature(base_model, test_loader, e_mean, e_std, device=device)
    r2 = r2.detach().cpu().numpy()
    _logger.info(f"[base] mean test R2: {float(np.nanmean(r2)):.4f}")
    conf_eval = evaluate_probe_confidence_model(
        conf_model=conf_model,
        dataset=val_conf_ds,
        device=device,
        batch_size=conf_cfg.batch_size,
        title="Validation synthetic probe confidence",
    )
    results = {
        "test_r2": {
            "split": "test",
            "n_test_insertions": len(split_info["p_te_names"]),
            "mean_r2": float(np.nanmean(r2)),
            "per_feature": dict(zip(FEATURE_LIST, r2.tolist())),
        },
        "confidence_validation": {
            "split": "validation (synthetic misalignments)",
            "accuracy": float(conf_eval["acc"]),
            "confusion_matrix": np.asarray(conf_eval["cm"]).tolist(),
            "classes": ["good", "suspicious"],
            "n_valid_channels": len(conf_eval["labels"]),
        },
    }

    # ----- the publish-ready release -----
    meta = dict(
        RANDOM_SEED=cfg.seed,
        VINTAGE=vintage,
        MODEL_CLASS="NeighborInpaintingModel",
        FEATURES=list(FEATURE_LIST),
        F_CTX=f_ctx,
        D_MODEL=cfg.d_model,
        NHEAD=cfg.nhead,
        DEPTH=cfg.depth,
        DROP=cfg.drop,
        USE_POSITIONS=bool(cfg.use_positions),
        RADIUS_UM=float(cfg.radius_um),
        M_MAX=cfg.m_max,
        ALLOW_SAME_PROBE=False,
        N_CELL_PCS=cfg.n_cell_pcs,
        N_GENE_PCS=cfg.n_gene_pcs,
        CONTEXT_SOURCES=dict(
            merfish=dict(
                level=ctx_cfg.merfish_level,
                volume='iblatlas.genomics.merfish.load_volume(label="processed", include_non_neuronal=True)',
            ),
            agea=dict(volume='iblatlas.genomics.agea.load(label="processed")'),
        ),
        TRAINING=dict(
            training_size=len(split_info["p_tr_names"]),
            validation_size=len(split_info["p_va_names"]),
            testing_size=len(split_info["p_te_names"]),
            best_epoch=int(best_epoch),
            mean_test_r2=float(np.nanmean(r2)),
        ),
        DATA=dict(project=cfg.project, agg=cfg.agg, table="raw_ephys_features_denoised.pqt"),
        PREPROCESSING=dict(
            clip_percentiles=[0.5, 99.5],
            clipping="per feature, thresholds from the training channels",
            standardisation="clipped training channels (features); all non-recorded atlas voxels (context)",
            stats_file=model_registry.ENCODER_STATS_FILE,
            hemisphere="x mirrored to the left hemisphere about the atlas midline (ephysatlas.hemispheres.MIDLINE_X, 44 um left of bregma)",
        ),
        PREDICTION=dict(trilinear_context=cfg.trilinear_context, neighbour_draws=cfg.neighbour_draws),
        CONFIDENCE=dict(architecture=conf_architecture, training=asdict(conf_cfg)),
        HYPERPARAMETERS=dict(**asdict(cfg), feature_groups=FEATURE_GROUPS),
    )
    # The bank is exactly the one the model trained against; its pid entries are probe indices.
    bank_pid = np.array([str(pid_names[int(i)]) for i in handles["bank_pid"]], dtype=str)
    split_info = {
        **split_info,
        "seed": cfg.seed,
        "excluded_pids": sorted(pid_qc_filter.excluded_pids()),
        "source": (split_manifest or {}).get("source", split_info.get("source")),
    }
    def write_release():
        return write_spatial_release(
            path_model,
            base_model,
            meta,
            handles["bank_xyz"],
            handles["bank_feat"],
            bank_pid,
            conf_model=conf_model,
            conf_architecture=conf_architecture,
            split_info=split_info,
            preprocessing_stats=preprocessing_stats,
            results=results,
            training=dict(
                best_epoch=int(best_epoch),
                best_value=float(best_value),
                meters=base_meters,
                confidence=conf_info,
            ),
        )

    manifest = write_release()

    # ----- the held-out R2 of what the release predicts, through its own ``predict`` -----
    # The figure above scores the training collate: nearest voxel, one random neighbour set.
    xyz, y = held_out_channels(test_loader, e_mean, e_std)
    encoder = SpatialEncoder(path_model, index=manifest, device=str(device))
    r2 = r2_per_feature(y, encoder.predict_xyz(xyz))
    _logger.info(f"[release] mean test R2 through predict: {float(np.nanmean(r2)):.4f}")
    results["test_r2"]["mean_r2"] = float(np.nanmean(r2))
    results["test_r2"]["per_feature"] = dict(zip(FEATURE_LIST, r2.tolist()))
    meta["TRAINING"]["mean_test_r2"] = float(np.nanmean(r2))
    manifest = write_release()
    _logger.info(f"wrote release at {path_model} (task={manifest['task']}) in {time.time() - start:.0f} s")
    return path_model


def package_and_publish(path_model: Path, vintage: str, *, upload: bool, release_tag: str = None) -> None:
    """Card, golden example + selftest, checksums; then optionally upload to the Hub, tagged
    ``release_tag`` (default: ``vintage``)."""
    from ephys_atlas.publishing import package_model, publish_model

    features_dir = data_dir.joinpath("ea_active", vintage, "agg_full")
    tag = release_tag or vintage
    package_model(path_model, repo_id=REPO_ID, revision=tag, features=features_dir)
    if upload:
        publish_model(path_model, repo_id=REPO_ID, revision=tag)
    else:
        _logger.info(f"not uploaded (--no-upload). Publish later with --mode publish --model-dir {path_model}")


# %% ---------------------------------------------------------------------------------------------
# Inference example
# ------------------------------------------------------------------------------------------------
def inference(vintage: str, device, model_id: str = None) -> Path:
    """Load the published model, self-test it and predict features along a synthetic probe."""
    import matplotlib.pyplot as plt
    from ephys_atlas.anatomy import synthetic_probe
    from ephysatlas import load_pretrained

    out_dir = results_dir.joinpath("channel_model_inference", vintage)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_pretrained(model_id or REPO_ID, revision=vintage, device=device)
    model.selftest()
    _logger.info(f"loaded {model.index['model_id']} ({len(model.features)} features); selftest passed")

    probe = synthetic_probe()
    predictions = model.predict(probe.loc[:, ["x", "y", "z"]])
    table = probe.join(predictions)
    table.to_csv(out_dir.joinpath("synthetic_probe_predictions.csv"))
    print(table.iloc[:: max(1, len(table) // 10)].loc[:, ["acronym", "z"] + list(predictions.columns[:4])])

    # One feature from each group, along depth, with the region boundaries of the trajectory.
    shown = [f for f in ("rms_lf", "psd_delta", "rms_ap", "spike_width_secs") if f in model.features]
    depth_um = (probe["z"].max() - probe["z"]) * 1e6
    fig, axes = plt.subplots(1, len(shown), figsize=(3 * len(shown), 6), sharey=True)
    for ax, feature in zip(np.atleast_1d(axes), shown):
        scale, unit = (1e3, " (ms)") if feature.endswith("_secs") else (1.0, "")
        ax.plot(predictions[f"pred_{feature}"].to_numpy() * scale, depth_um)
        ax.set_title(feature + unit)
        for boundary in np.flatnonzero(probe["acronym"].to_numpy()[1:] != probe["acronym"].to_numpy()[:-1]):
            ax.axhline(depth_um.iloc[boundary], color="0.8", lw=0.5)
    np.atleast_1d(axes)[0].set_ylabel("depth along the synthetic probe (um)")
    np.atleast_1d(axes)[0].invert_yaxis()
    fig.suptitle(f"channel-level model {model.index['model_id']}: vertical probe at ML=-2 mm AP=-2 mm")
    fig.tight_layout()
    fig.savefig(out_dir.joinpath("synthetic_probe_predictions.png"), dpi=150)
    _logger.info(f"wrote {out_dir}")
    return out_dir


# %% ---------------------------------------------------------------------------------------------
def main(argv=None):
    global data_dir, results_dir
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("inference", "train", "publish"), default=MODE)
    parser.add_argument("--vintage", default=VINTAGE)
    parser.add_argument(
        "--upload",
        action=argparse.BooleanOptionalAction,
        default=UPLOAD,
        help="train: push the packaged release to the Hub (default); --no-upload packages it locally only",
    )
    parser.add_argument("--data-dir", type=Path, default=data_dir, help="where downloads are stored")
    parser.add_argument("--results-dir", type=Path, default=results_dir, help="where outputs are written")
    parser.add_argument("--device", default=DEVICE, help="torch device; default: auto-detect")
    parser.add_argument("--epochs", type=int, default=None, help="train: override the model's epochs")
    parser.add_argument("--conf-epochs", type=int, default=None, help="train: override the confidence epochs")
    parser.add_argument(
        "--frozen-release",
        default=None,
        help="train: reuse the split and context volumes of this published release (repo id or "
        "directory), e.g. to retrain without invalidating the unit model",
    )
    parser.add_argument(
        "--frozen-revision",
        default=None,
        help="train: the Hub tag of --frozen-release (default: --vintage), e.g. 2026_W41 to train "
        "2026_W42 on the 2026_W41 split and context volumes",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="inference: a Hub repo id or local release directory instead of REPO_ID",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="publish: a packaged release directory")
    parser.add_argument("--release-tag", default=RELEASE_TAG,
                        help="train/publish: Hub tag and release name (default: --vintage)")
    parser.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST,
                        help="train: JSON split (train_pids, validation_pids, test_pids) to use")
    args = parser.parse_args(argv)
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)

    import torch
    from ephysatlas.spatial_encoder.utils import get_device

    device = torch.device(args.device) if args.device else get_device()
    if args.mode == "inference":
        inference(args.vintage, device, model_id=args.model)
    elif args.mode == "train":
        cfg = TrainConfig()
        cfg.epochs = args.epochs if args.epochs is not None else cfg.epochs
        cfg.conf_epochs = args.conf_epochs if args.conf_epochs is not None else cfg.conf_epochs
        path_model = train(
            args.vintage,
            device,
            cfg,
            frozen_release=args.frozen_release,
            frozen_revision=args.frozen_revision,
            release_tag=args.release_tag,
            split_manifest_path=args.split_manifest,
        )
        package_and_publish(path_model, args.vintage, upload=args.upload, release_tag=args.release_tag)
    else:
        from ephys_atlas.publishing import publish_model

        if args.model_dir is None:
            parser.error("--mode publish needs --model-dir")
        publish_model(args.model_dir, repo_id=REPO_ID, revision=args.release_tag or args.vintage)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
