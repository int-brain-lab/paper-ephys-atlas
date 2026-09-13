"""Tests for the per-seed hparams built by scripts/train_transformer_seeds.py.

These cover the only logic in that script: turning the CAPITAL config block into
the dict ``Predictor.__init__`` expects, with a seed-specific ``save_dir``. The
training loop itself sits behind a ``__main__`` guard, so importing the module
here is cheap (~2 s, the Predictor import) and starts no training.
"""

import importlib.util
from pathlib import Path

import pytest

# scripts/ is not an installed package (no __init__.py), so load the module from
# its path rather than importing it by name.
SCRIPT_PATH = (
    Path(__file__).parents[2] / "scripts" / "train_transformer_seeds.py"
)

# Keys Predictor.__init__ reads with [...] rather than .get(), i.e. the ones whose
# absence is a KeyError at construction time. See predictor.py:49-124.
REQUIRED_KEYS = (
    "data_version", "n_folds", "seed", "oversample", "reweight",
    "tilt_correction", "save_dir", "probe_geom", "add_depth", "add_target",
    "laterality_correct", "laterality_copy", "add_synthetic_data", "mapping",
    "filter_data",
)


@pytest.fixture(scope="module")
def train_script():
    """Import scripts/train_transformer_seeds.py as a module, by file path."""
    spec = importlib.util.spec_from_file_location(
        "train_transformer_seeds", SCRIPT_PATH
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_save_dir_is_seed_indexed_subdirectory(train_script):
    """Each run gets its own SEED<index> subdir, so runs never overwrite."""
    assert train_script.hparams_for_seed(0, 42)["save_dir"].endswith("SEED00")
    assert train_script.hparams_for_seed(1, 43)["save_dir"].endswith("SEED01")
    # The subdir is under SAVE_DIR, not somewhere else.
    assert train_script.hparams_for_seed(0, 42)["save_dir"].startswith(
        str(train_script.SAVE_DIR)
    )


def test_seed_value_is_the_seed_not_the_index(train_script):
    """The directory is named by index; the seed passed to Predictor is the seed."""
    assert train_script.hparams_for_seed(1, 43)["seed"] == 43


def test_hparams_carry_every_key_predictor_requires(train_script):
    """Catch a missing key here rather than mid-run with a KeyError."""
    hparams = train_script.hparams_for_seed(0, 42)
    missing = [key for key in REQUIRED_KEYS if key not in hparams]
    assert not missing, f"hparams missing keys Predictor requires: {missing}"
