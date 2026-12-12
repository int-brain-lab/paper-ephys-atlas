"""Train and publish, or try out, the unit-level interpolation model.

The unit-level model describes the spike-sorted units found at a brain position: a multimodal
autoencoder embeds each unit's waveform, 3D autocorrelogram and population coupling into a 60-D
latent; a hierarchical Gaussian mixture of 30 putative cell types, each split into at most 10
sub-types (top-down assignment), models those latents; the sub-type weights depend on the
molecular and cellular context at the position; and each sub-type's training units (its members,
from anywhere in the brain) express the prediction in waveform features. Its source code lives in
``ibleatools`` (``ephysatlas.unit_level_encoder``); this script is the user-facing driver.

Three modes:

``inference`` (default)
    Loads the published model from the Hugging Face Hub, checks it reproduces its shipped golden
    output (``selftest``), and predicts the putative cell-type composition and expected waveform
    phenotype along a synthetic probe trajectory. Writes a table and a figure to ``RESULTS_DIR``.
    Needs no IBL account.

``train``
    Prepares the unit dataset in ``DATA_DIR`` (downloads the IBL cells aggregates -- tens of GB --
    and needs ONE credentials for the IBL S3 bucket), trains the model, runs the held-out sanity
    test, and writes the publish-ready release to ``RESULTS_DIR/releases/ea-encoder-unit/``: the
    fitted stages, members readout, context volumes, split, training-data statistics, evaluation
    summary, golden example (the expected output of ``selftest``), model card and
    ``ephysatlas_model.json``. It is then pushed to ``int-brain-lab/ea-encoder-unit`` and tagged
    ``<release tag>`` unless ``--no-upload`` is given.

    The unit model reuses the frozen context volumes and probe split of the channel-level release
    ``CHANNEL_MODEL`` at ``CHANNEL_MODEL_REVISION``, so train and publish that one first
    (``scripts/run_channel_model.py``), or
    point ``--channel-model`` at its local release directory. With ``AUTOENCODER_FROM`` set, the
    autoencoder and the probe split of that earlier unit release are reused and only the mixture,
    the context networks and the readout are fitted.

``publish``
    Uploads an already packaged release directory (``--model-dir``).

Usage::

    python scripts/run_unit_model.py                             # inference example
    python scripts/run_unit_model.py --mode train                # train, package and publish
    python scripts/run_unit_model.py --mode train --no-upload    # train and package locally
    python scripts/run_unit_model.py --mode publish --model-dir <release directory>

Before uploading, authenticate once with ``hf auth login`` (or set ``HF_TOKEN``) using a token with
write access to the ``int-brain-lab`` organisation. The repository is created private; make it
public in the Hub web UI once reviewed.
"""

# %%
import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR

logging.basicConfig(level=logging.INFO, format="%(levelname)-8s %(name)s: %(message)s")
_logger = logging.getLogger("run_unit_model")

# %% ---------------------------------------------------------------------------------------------
# User settings. Every one of them can also be given on the command line (see --help).
# ------------------------------------------------------------------------------------------------
MODE = "inference"  # "inference", "train" or "publish"
REPO_ID = "int-brain-lab/ea-encoder-unit"
RELEASE_TAG = "1.0.0"  # Hub tag (model version) of the unit-level release
CHANNEL_MODEL = "int-brain-lab/ea-encoder-channel"  # or a local channel release directory
CHANNEL_MODEL_REVISION = "1.0.0"  # Hub tag (model version) of CHANNEL_MODEL; ignored for a directory
# Reuse the autoencoder and the probe split of this earlier unit release (repo id or local release
# directory, and its tag), trained on the same data; None trains a new autoencoder.
AUTOENCODER_FROM = None
# The probe split to train on (make_release_split.py: insertions the QC marks bad for their
# alignment, AP band or waveforms left out); None: the channel-level release's split.
# The 0.0.1 split: the paper's split counts assume the same split for every release.
SPLIT_MANIFEST = RESULTS_DIR / "releases" / "splits" / "split_0.0.1_unit.json"
# Unit tables under DATA_DIR/UNIT_PROJECT/cells_aggregates/<ephysatlas.data.CELLS_AGGREGATES_LABEL>/:
# the 2026_W50 cells aggregates, every unit on its peak channel and restricted to the 1,049 insertions
# of the 2026_W50 feature release (scripts/build_release_2026_W50.py).
UNIT_PROJECT = "ibl_neuropixel_brainwide_01"
UPLOAD = True  # train mode: push the packaged release to REPO_ID, tagged RELEASE_TAG (--no-upload: local only)
DEVICE = None  # None: cuda if available, else cpu

# Everything downloaded goes under DATA_DIR, everything produced under RESULTS_DIR. Both default to
# ~/ephys-atlas/{data,results}, outside this repository (see ephys_atlas.paths).
data_dir = DATA_DIR
results_dir = RESULTS_DIR


def make_config(channel_model_revision: str, channel_model: str, release_tag: str, device=None):
    """The unit-model configuration, with every path under data_dir / results_dir."""
    from ephysatlas.unit_level_encoder import Config

    cfg = Config(
        channel_model_revision=channel_model_revision,
        channel_model=str(channel_model),
        project=UNIT_PROJECT,
        data_dir=data_dir,
        # One prepared-data directory per release: the cached arrays do not record which
        # insertions were left out.
        prepared_data_dir=data_dir.joinpath("unit_level_model_data", f"prepared_data_{release_tag}"),
        model_dir=results_dir.joinpath("training_runs", "unit_model", release_tag),
        output_dir=results_dir.joinpath("unit_level_model_results", release_tag),
    )
    if device is not None:
        cfg.device = str(device)
    return cfg


# %% ---------------------------------------------------------------------------------------------
# Training
# ------------------------------------------------------------------------------------------------
def summary(bundle, test_metrics: dict, release_tag: str) -> dict:
    """The compact summary of a trained unit model, published as ``results/summary.json``."""
    from ephysatlas.data import CELLS_AGGREGATES_LABEL

    cfg = bundle.cfg
    data = bundle.data
    mixture = bundle.mixture

    def _count(code):
        mask = data.split == code
        return int(mask.sum()), len(np.unique(data.pids[mask]))

    (n_train, p_train), (n_val, p_val), (n_test, p_test) = (_count(c) for c in (0, 1, 2))
    return {
        "model_name": f"hierarchical_gmm_{mixture.n_types}_types_{mixture.n_subtypes}_subtypes",
        "model_version": release_tag,
        "data_vintage": CELLS_AGGREGATES_LABEL,
        "architecture": {
            "modalities": list(cfg.active_modalities()),
            "modality_latent_dim": int(cfg.modality_latent_dim),
            "joint_latent_dim": int(cfg.latent_dim()),
            "density": "hierarchical Gaussian mixture, full covariances",
            "n_types": int(mixture.n_types),
            "n_subtypes": int(mixture.n_subtypes),
            "max_subtypes_per_type": int(cfg.max_subtypes),
            "min_units_per_subtype": int(cfg.min_units_per_subtype),
            "assignment": "top-down: P(k, j | z) = P(k | z) P(j | k, z), P(j | k, z) among the sub-types of k",
            "context_conditioning": "sub-type weights gamma_k(x) gamma_j|k(x), from two context networks",
            "context_definition": f"{cfg.n_cell_pcs} MERFISH PCs + {cfg.n_gene_pcs} AGEA PCs",
            "phenotype_readout": (
                "members: each sub-type's TRAIN units from anywhere in the brain, weighted by their "
                "top-down posterior of the sub-type"
            ),
        },
        "split_counts": {
            "train_units": n_train,
            "validation_units": n_val,
            "test_units": n_test,
            "train_pids": p_train,
            "validation_pids": p_val,
            "test_pids": p_test,
        },
        "heldout_basic_test": test_metrics,
        "invariants": [
            "TEST PIDs are never used for AE/mixture/context training or as readout members.",
            "The type and sub-type means and covariance matrices are global.",
            "Molecular context changes only the sub-type weights gamma_k(x) gamma_j|k(x).",
            "A unit's sub-type always lies inside its type (top-down assignment).",
            "Positions are folded onto one hemisphere about the atlas midline (ephysatlas.hemispheres.MIDLINE_X).",
        ],
    }


def train(
    cfg,
    release_tag: str,
    *,
    reuse_checkpoints: bool = False,
    autoencoder_from=AUTOENCODER_FROM,
    split_manifest_path=SPLIT_MANIFEST,
) -> Path:
    """Prepare the data, train (or reload) the model and write its publish-ready release.

    Args:
        cfg: Unit-model configuration from :func:`make_config`.
        release_tag (str): Hub tag of the release.
        reuse_checkpoints (bool, optional): Skip training and package the model already trained
            under ``cfg.model_dir``.
        autoencoder_from (tuple, optional): ``(repo id or directory, tag)`` of an earlier unit
            release whose autoencoder and probe split are reused; None trains a new autoencoder on
            the channel model's split.
        split_manifest_path (Path, optional): JSON probe split (``train_pids``,
            ``validation_pids``, ``test_pids``) used when no autoencoder is reused; None: the
            channel-level release's split.

    Returns:
        Path: The release directory.
    """
    import shutil

    from ephys_atlas.release import write_unit_release
    from ephysatlas import model_registry
    from ephysatlas.models.unit_encoder import UnitEncoder
    from ephysatlas.unit_level_encoder import load_unit_model, prepare_unit_data, train_unit_model
    from ephysatlas.unit_level_encoder.pipeline import basic_test

    start = time.time()
    autoencoder, split = None, None
    if autoencoder_from is not None:
        source, tag = autoencoder_from
        source_dir = Path(source) if Path(str(source)).is_dir() else model_registry.resolve_model(source, revision=tag)
        autoencoder = source_dir.joinpath(model_registry.UNIT_AE_FILE)
        split = UnitEncoder(source_dir).split()
        _logger.info(f"reusing the autoencoder and split of {source}@{tag}")
    elif split_manifest_path is not None:
        split = json.loads(Path(split_manifest_path).read_text())
        _logger.info(f"split from {split_manifest_path}")
    data = prepare_unit_data(cfg, split_manifest=split)
    if reuse_checkpoints:
        bundle = load_unit_model(cfg, source="local", data=data)
    else:
        bundle = train_unit_model(cfg, data=data, autoencoder_checkpoint=autoencoder)
    test_metrics = basic_test(bundle)
    print(json.dumps(test_metrics, indent=2))
    run_summary = summary(bundle, test_metrics, release_tag)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.joinpath("summary.json").write_text(json.dumps(run_summary, indent=2))

    path_model = results_dir.joinpath("releases", REPO_ID.split("/")[-1], f"{release_tag}_unit")
    if path_model.exists():
        shutil.rmtree(path_model)
    write_unit_release(
        path_model,
        bundle,
        context_dir=cfg.prepared_data_dir.joinpath("context_atlas"),
        release_tag=release_tag,
        results={"summary": run_summary},
    )
    _logger.info(f"wrote release at {path_model} in {time.time() - start:.0f} s")
    return path_model


def package_and_publish(path_model: Path, release_tag: str, *, upload: bool) -> None:
    """Card, golden example + selftest, checksums; then optionally upload to the Hub."""
    from ephys_atlas.publishing import package_model, publish_model

    package_model(path_model, repo_id=REPO_ID, revision=release_tag)
    if upload:
        publish_model(path_model, repo_id=REPO_ID, revision=release_tag)
    else:
        _logger.info(f"not uploaded (--no-upload). Publish later with --mode publish --model-dir {path_model}")


# %% ---------------------------------------------------------------------------------------------
# Inference example
# ------------------------------------------------------------------------------------------------
def inference(release_tag: str, device, model_id: str = None) -> Path:
    """Load the published model, self-test it and predict unit phenotypes along a synthetic probe."""
    import matplotlib.pyplot as plt
    from ephys_atlas.anatomy import synthetic_probe
    from ephysatlas import load_pretrained

    out_dir = results_dir.joinpath("unit_model_inference", release_tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    model = load_pretrained(model_id or REPO_ID, revision=release_tag, device=device)
    model.selftest()
    _logger.info(f"loaded {model.index['model_id']}; selftest passed")

    probe = synthetic_probe(pitch_um=40.0)
    positions = probe.loc[:, ["x", "y", "z"]]
    predictions = model.predict(positions)
    weights = model.mixture_weights(positions, level="type")
    table = probe.join(predictions).join(weights)
    table.to_csv(out_dir.joinpath("synthetic_probe_predictions.csv"))
    print(table.iloc[:: max(1, len(table) // 10)].loc[:, ["acronym", "z"] + list(predictions.columns[:3])])

    depth_um = ((probe["z"].max() - probe["z"]) * 1e6).to_numpy()
    shown = [
        c
        for c in ("pred_peak_to_trough_ratio_log", "pred_spike_width_secs", "pred_spatial_spread_um")
        if c in predictions.columns
    ]
    fig, axes = plt.subplots(1, 1 + len(shown), figsize=(4 + 3 * len(shown), 6), sharey=True,
                             gridspec_kw={"width_ratios": [2] + [1] * len(shown)})
    axes = np.atleast_1d(axes)
    cumulative = np.cumsum(weights.to_numpy(), axis=1)
    lower = np.zeros(len(weights))
    colors = plt.get_cmap("turbo", weights.shape[1])
    for k in range(weights.shape[1]):
        axes[0].fill_betweenx(depth_um, lower, cumulative[:, k], color=colors(k), lw=0)
        lower = cumulative[:, k]
    axes[0].set(xlim=(0, 1), xlabel="putative cell-type composition", ylabel="depth along the synthetic probe (um)")
    for ax, column in zip(axes[1:], shown):
        scale, unit = (1e3, " (ms)") if column.endswith("_secs") else (1.0, "")
        ax.plot(predictions[column].to_numpy() * scale, depth_um)
        ax.set_title(column.removeprefix("pred_") + unit)
    for ax in axes:
        for boundary in np.flatnonzero(probe["acronym"].to_numpy()[1:] != probe["acronym"].to_numpy()[:-1]):
            ax.axhline(depth_um[boundary], color="0.8", lw=0.5)
    axes[0].invert_yaxis()
    fig.suptitle(f"unit-level model {model.index['model_id']}: vertical probe at ML=-2 mm AP=-2 mm")
    fig.tight_layout()
    fig.savefig(out_dir.joinpath("synthetic_probe_predictions.png"), dpi=150)
    _logger.info(f"wrote {out_dir}")
    return out_dir


# %% ---------------------------------------------------------------------------------------------
def main(argv=None):
    global data_dir, results_dir
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("inference", "train", "publish"), default=MODE)
    parser.add_argument("--channel-model-revision", default=CHANNEL_MODEL_REVISION,
                        help="train: Hub tag (model version) of --channel-model")
    parser.add_argument("--release-tag", default=RELEASE_TAG, help="Hub tag of the unit-level release")
    parser.add_argument("--channel-model", default=CHANNEL_MODEL,
                        help="train: channel-level release (repo id or directory) providing context and split")
    parser.add_argument(
        "--upload",
        action=argparse.BooleanOptionalAction,
        default=UPLOAD,
        help="train: push the packaged release to the Hub (default); --no-upload packages it locally only",
    )
    parser.add_argument("--reuse-checkpoints", action="store_true",
                        help="train: package the model already trained under the results directory")
    parser.add_argument("--data-dir", type=Path, default=data_dir, help="where downloads are stored")
    parser.add_argument("--results-dir", type=Path, default=results_dir, help="where outputs are written")
    parser.add_argument("--device", default=DEVICE, help="torch device; default: cuda if available")
    parser.add_argument("--model", default=None, help="inference: a Hub repo id or local release directory")
    parser.add_argument("--model-dir", type=Path, default=None, help="publish: a packaged release directory")
    parser.add_argument("--split-manifest", type=Path, default=SPLIT_MANIFEST,
                        help="train: JSON probe split (default: SPLIT_MANIFEST)")
    args = parser.parse_args(argv)
    data_dir, results_dir = Path(args.data_dir), Path(args.results_dir)

    if args.mode == "inference":
        inference(args.release_tag, args.device, model_id=args.model)
    elif args.mode == "train":
        cfg = make_config(args.channel_model_revision, args.channel_model, args.release_tag, device=args.device)
        path_model = train(cfg, args.release_tag, reuse_checkpoints=args.reuse_checkpoints,
                           split_manifest_path=args.split_manifest)
        package_and_publish(path_model, args.release_tag, upload=args.upload)
    else:
        from ephys_atlas.publishing import publish_model

        if args.model_dir is None:
            parser.error("--mode publish needs --model-dir")
        publish_model(args.model_dir, repo_id=REPO_ID, revision=args.release_tag)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
