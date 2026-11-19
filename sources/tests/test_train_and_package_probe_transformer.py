"""Tests for sources/training/train_probe_transformer.py.

Covers the two things in that script that are not training: the per-seed hparams, and
``package_release`` -- which turns a directory of finished training runs into a release that
``ephysatlas.load_pretrained`` can open. The training loop sits behind a ``__main__`` guard, so
importing the module here starts nothing.

The packaging tests write tiny but *real* ProbeTransformers (the same class ibleatools serves, via
paper's re-export), so the last test is an end-to-end proof of the cross-repo contract: paper
packages the release, ibleatools loads it and predicts from it.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# sources/training/ is not an installed package (no __init__.py), so load the module from its path.
SCRIPT_PATH = Path(__file__).parents[1] / "training" / "train_probe_transformer.py"

# Keys Predictor.__init__ reads with [...] rather than .get(), i.e. the ones whose absence is a
# KeyError at construction time.
REQUIRED_KEYS = (
    "data_version", "n_folds", "seed", "oversample", "reweight",
    "tilt_correction", "save_dir", "probe_geom", "add_depth", "add_target",
    "laterality_correct", "laterality_copy", "add_synthetic_data", "mapping",
    "filter_data",
)

CLASSES = [315, 549, 997]  # real Cosmos ids: Isocortex, TH, root
ACRONYMS = ["Isocortex", "TH", "root"]
FEATURES = ["rms_ap", "rms_lf", "psd_delta"]
MODEL_CONFIG = {
    "d_model": 8,
    "n_heads": 2,
    "n_transformer_layers": 1,
    "dropout": 0.0,
    "n_features": len(FEATURES),
    "n_classes": len(CLASSES),
    "n_merfish": 0,
    "temperature": 1.0,
    "model_type": "transformer",
}


@pytest.fixture(scope="module")
def script():
    """Import the training script as a module, by file path."""
    spec = importlib.util.spec_from_file_location(
        "train_probe_transformer", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_seed(seed_dir: Path, seed: int, labels: dict = None, features: list = None):
    """Write one finished-looking training run: weights, feature scaler and per-seed manifest."""
    import torch

    from ephysatlas.models.probe_transformer import ProbeTransformer

    features = FEATURES if features is None else features
    labels = {"ids": CLASSES, "acronyms": ACRONYMS} if labels is None else labels
    config = {**MODEL_CONFIG, "n_features": len(features), "n_classes": len(labels["ids"])}

    seed_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)  # distinct weights per seed, so the ensemble is a real average
    model = ProbeTransformer(
        n_features=config["n_features"],
        n_classes=config["n_classes"],
        d_model=config["d_model"],
        n_heads=config["n_heads"],
        n_layers=config["n_transformer_layers"],
        dropout=config["dropout"],
    )
    torch.save(model.state_dict(), seed_dir / "best_model.pt")
    np.savez(
        seed_dir / "feature_scaler.npz",
        mean=np.zeros(len(features), np.float32),
        std=np.ones(len(features), np.float32),
    )
    # A stray diagnostic, to pin that packaging copies only the weights and the scaler.
    (seed_dir / "training_curves.png").write_bytes(b"not a real png")
    manifest = {
        "model_config": config,
        "weights_file": "best_model.pt",
        "scaler_file": "feature_scaler.npz",
        "features": list(features),
        "mapping": "Cosmos",
        "labels": labels,
        "seed": seed,
        "preprocessing": {
            "data_version": "2026_W37",
            "add_target": False,
            "add_depth": False,
            "laterality_correct": False,
            "drop_feature": None,
        },
    }
    (seed_dir / "ephysatlas_model.json").write_text(json.dumps(manifest, indent=2))
    return seed_dir


@pytest.fixture
def trained_runs(tmp_path):
    """A SAVE_DIR holding two finished runs, SEED00 and SEED01."""
    save_dir = tmp_path / "outputs"
    for index, seed in enumerate((42, 43)):
        _write_seed(save_dir / f"SEED{index:02d}", seed)
    return save_dir


def _features_frame() -> pd.DataFrame:
    """A tiny two-probe features table, indexed by (pid, channel), carrying axial_um."""
    rng = np.random.default_rng(0)
    index, rows = [], []
    for pid in ("pid_a", "pid_b"):
        for channel in range(5):
            index.append((pid, channel))
            rows.append(rng.normal(size=len(FEATURES)))
    df = pd.DataFrame(
        rows,
        columns=FEATURES,
        index=pd.MultiIndex.from_tuples(index, names=["pid", "channel"]),
    )
    df["axial_um"] = np.tile(np.arange(5) * 20.0, 2)
    return df


# -- hparams ------------------------------------------------------------------------------


def test_save_dir_is_seed_indexed_subdirectory(script):
    """Each run gets its own SEED<index> subdir under the given save_dir, so runs never overwrite."""
    save_dir = Path("/tmp/outputs")
    assert script.hparams_for_seed(0, 42, save_dir)["save_dir"] == str(save_dir / "SEED00")
    assert script.hparams_for_seed(1, 43, save_dir)["save_dir"] == str(save_dir / "SEED01")


def test_seed_value_is_the_seed_not_the_index(script):
    """The directory is named by index; the seed passed to Predictor is the seed."""
    assert script.hparams_for_seed(1, 43, Path("/tmp/outputs"))["seed"] == 43


def test_hparams_carry_every_key_predictor_requires(script):
    """Catch a missing key here rather than mid-run with a KeyError."""
    hparams = script.hparams_for_seed(0, 42, Path("/tmp/outputs"))
    missing = [key for key in REQUIRED_KEYS if key not in hparams]
    assert not missing, f"hparams missing keys Predictor requires: {missing}"


def test_features_dir_is_passed_through_to_predictor(script):
    """Predictor reads the feature directory from hparams; nothing is hardcoded."""
    hparams = script.hparams_for_seed(0, 42, Path("/tmp/outputs"), Path("/tmp/feats"))
    assert hparams["features_dir"] == "/tmp/feats"


def test_overrides_reach_predictor(script):
    """The vintage, split and epoch count from the command line override the HPARAMS defaults."""
    hparams = script.hparams_for_seed(
        0, 42, Path("/tmp/outputs"), data_version="2026_W39", split_dir="/tmp/split", nn_epochs=2
    )
    assert hparams["data_version"] == "2026_W39"
    assert hparams["split_dir"] == "/tmp/split"
    assert hparams["nn_epochs"] == 2


# -- command line -------------------------------------------------------------------------


def test_cli_derives_split_and_output_dirs_from_the_vintage(script):
    """--vintage, --model-version and --data-dir suffice; the split and output folders follow."""
    args = script.parse_args(
        ["--vintage", "2026_W39", "--model-version", "0.0.1", "--data-dir", "/tmp/features"]
    )
    assert args.split_dir == SCRIPT_PATH.parent / "splits" / "2026_W39"
    assert args.out_dir == Path("/tmp/features") / "models" / "2026_W39_probe_transformer"
    assert args.seeds == script.SEEDS
    assert args.epochs is None  # keep the HPARAMS epoch count unless asked otherwise


def test_cli_requires_vintage_and_data_dir(script):
    """A run without a vintage or a features directory is ambiguous, so it is refused."""
    with pytest.raises(SystemExit):
        script.parse_args(["--vintage", "2026_W39"])
    with pytest.raises(SystemExit):
        script.parse_args(["--data-dir", "/tmp/features"])


# -- split --------------------------------------------------------------------------------


def test_check_split_dir_accepts_the_three_split_files(script, tmp_path):
    """The folder make_train_val_test_split.py writes passes the check."""
    for name in ("train", "val", "test"):
        (tmp_path / f"{name}.txt").write_text("pid_a\npid_b\n")
    script.check_split_dir(tmp_path)


def test_check_split_dir_points_at_the_split_script_when_missing(script, tmp_path):
    """Without the split, Predictor would silently drop every probe, so fail early and say why."""
    (tmp_path / "train.txt").write_text("pid_a\npid_b\n")
    with pytest.raises(FileNotFoundError, match="make_train_val_test_split.py"):
        script.check_split_dir(tmp_path)


# -- packaging ----------------------------------------------------------------------------


def test_package_release_writes_the_public_manifest(script, trained_runs, tmp_path):
    """The root manifest carries what load_pretrained dispatches on and predicts with."""
    release = script.package_release(trained_runs, tmp_path / "release", "0.0.1")
    index = json.loads((release / "ephysatlas_model.json").read_text())

    assert index["model_class"] == "ProbeTransformer"
    assert index["artifacts"]["seeds"] == ["SEED00", "SEED01"]
    assert index["config"]["classes"] == CLASSES
    assert index["config"]["class_acronyms"] == ACRONYMS
    assert index["inputs"]["features"] == FEATURES
    assert index["inputs"]["position_column"] == "axial_um"
    assert index["model_version"] == "0.0.1"
    assert index["data_vintage"] == "2026_W37"
    assert "vintage" not in index
    assert index["training"]["seeds"] == [42, 43]

    # Weights and scaler are copied; training diagnostics are not published.
    for name in ("SEED00", "SEED01"):
        assert (release / name / "best_model.pt").exists()
        assert (release / name / "feature_scaler.npz").exists()
        assert not (release / name / "training_curves.png").exists()


def test_packaged_checksums_verify(script, trained_runs, tmp_path):
    """checksums.json covers the release and passes the loader's own verification."""
    from ephysatlas import model_registry

    release = script.package_release(trained_runs, tmp_path / "release", "0.0.1")
    assert model_registry.verify_checksums(release, missing_ok=False) is True


def test_package_release_rejects_seeds_with_different_label_spaces(script, tmp_path):
    """Averaging probabilities over different class vectors would be meaningless."""
    save_dir = tmp_path / "outputs"
    _write_seed(save_dir / "SEED00", 42)
    _write_seed(
        save_dir / "SEED01", 43, labels={"ids": [315, 549], "acronyms": ["Isocortex", "TH"]}
    )
    with pytest.raises(ValueError, match="cannot form one ensemble"):
        script.package_release(save_dir, tmp_path / "release", "0.0.1")


def test_package_release_needs_trained_seeds(script, tmp_path):
    """An empty output directory is a clear error, not an empty release."""
    with pytest.raises(FileNotFoundError, match="train first"):
        script.package_release(tmp_path / "empty", tmp_path / "release", "0.0.1")


@pytest.fixture(scope="module")
def publish():
    """Import sources/scripts/publish_model_to_hf.py by path; it is not a package either."""
    path = Path(__file__).parents[1] / "scripts" / "publish_model_to_hf.py"
    spec = importlib.util.spec_from_file_location("publish_model_to_hf", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_transformer_task_is_registered_for_publishing(publish):
    """The publish tool refuses unknown families, so the registration is the gate."""
    from ephys_atlas import model_packaging

    task = model_packaging.TASK_CHANNEL_TRANSFORMER
    assert task in publish.CARD_RENDERERS
    # Not the XGBoost repo: a separate family publishes to a separate repository.
    assert publish._default_repo_id(task).endswith("ea-decoder-channel-transformer")


def test_write_card_renders_the_transformer_card(script, publish, trained_runs, tmp_path):
    """Renders with every placeholder supplied -- an unsupplied one raises KeyError by design."""
    release = script.package_release(trained_runs, tmp_path / "release", "0.0.1")
    index = json.loads((release / "ephysatlas_model.json").read_text())

    publish.write_card(
        release, index, "int-brain-lab/ea-decoder-channel-transformer", "0.0.1"
    )
    card = (release / "README.md").read_text()

    assert (release / "LICENSE").exists()
    assert "{" not in card, "an unfilled placeholder survived into the rendered card"
    # Claims specific to this family, not borrowed from the XGBoost card.
    assert "seed_agreement" in card and "axial_um" in card
    assert "2026_W37" in card
    assert "fold_agreement" not in card


def test_packaged_release_loads_and_predicts(script, trained_runs, tmp_path):
    """End-to-end: what paper packages, ibleatools loads and predicts from."""
    from ephysatlas import load_pretrained

    release = script.package_release(trained_runs, tmp_path / "release", "0.0.1")
    model = load_pretrained(release)
    df = _features_frame()

    out = model.predict(df, estimator="ensemble")
    assert len(out) == len(df)
    assert set(out["predicted_atlas_id"]).issubset(CLASSES)
    np.testing.assert_allclose(
        out[[f"p_{a}" for a in ACRONYMS]].to_numpy().sum(axis=1), 1.0, rtol=1e-5
    )
    # Two seeds were averaged, so agreement is a real fraction rather than NaN.
    assert ((out["seed_agreement"] >= 0) & (out["seed_agreement"] <= 1)).all()

    # global uses SEED00 alone, so it has nothing to agree with.
    assert model.predict(df, estimator="global")["seed_agreement"].isna().all()
