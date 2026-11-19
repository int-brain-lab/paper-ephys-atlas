"""The unit-level model's training output becomes a publish-ready, loadable release.

Trains the whole pipeline (``ephysatlas.unit_level_encoder.train_unit_model``) on tiny synthetic
units with a shrunk configuration -- seconds on CPU -- then writes the release
(``ephys_atlas.release.write_unit_release``), packages it (card, golden example, selftest,
checksums; ``ephys_atlas.publishing.package_model``) and loads it back through ``load_pretrained``.
Context sampling and the example positions are replaced by deterministic stand-ins, so neither the
Allen atlas download nor IBL data is needed. It checks the wiring, not learned quality.

IMPORTANT -- run this file in its own process::

    pytest sources/tests/test_unit_model_release.py

It pulls in torch, which segfaults alongside a module-scope xgboost on macOS arm64. The guard in
:func:`setUpModule` fails loudly rather than segfaulting if something else already imported xgboost.
"""

import json
import platform
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

# ephysatlas.unit_level_encoder.waveform_features.FEATURE_NAMES, spelled out so that importing
# this module does not import torch (see setUpModule).
FEATURES = [
    "depolarisation_slope",
    "recovery_slope",
    "repolarisation_slope",
    "spatial_spread_um",
    "tip_val",
    "spike_width_secs",
    "predepolarisation_width_secs",
    "spike_amplitude",
    "peak_to_trough_ratio_log",
    "polarity",
]


def setUpModule():
    if "xgboost" in sys.modules and sys.platform == "darwin" and platform.machine() == "arm64":
        raise RuntimeError(
            "xgboost is already imported in this process; loading torch as well segfaults on "
            "macOS arm64. Run this file in its own pytest process."
        )


class FakeContextManager:
    """Deterministic stand-in for ``ContextAtlasManager``: a smooth 50 + 50-D context of position."""

    def __init__(self):
        rng = np.random.default_rng(3)
        self.w_cell = rng.normal(size=(3, 50)) * 400.0
        self.w_gene = rng.normal(size=(3, 50)) * 400.0

    def sample_context_numpy_m(self, xyz_m, mode="clip"):
        xyz = np.asarray(xyz_m, np.float64)
        xyz = np.column_stack([-np.abs(xyz[:, 0]), xyz[:, 1], xyz[:, 2]])
        return {
            "cell_pc": np.sin(xyz @ self.w_cell).astype(np.float32),
            "gene_pc": np.cos(xyz @ self.w_gene).astype(np.float32),
        }


FAKE_CONTEXT = FakeContextManager()


def _positions(n, seed):
    rng = np.random.default_rng(seed)
    xyz = np.column_stack(
        [-rng.uniform(0.5e-3, 4e-3, n), rng.uniform(-7e-3, 2e-3, n), rng.uniform(-5.5e-3, -0.5e-3, n)]
    )
    return xyz.astype(np.float32)


def _synthetic_units(cfg, n_probes=24, units_per_probe=30, seed=0):
    """A small UnitData: 16 train, 4 validation and 4 test probes of random units."""
    from ephysatlas.unit_level_encoder.data import UnitData

    rng = np.random.default_rng(seed)
    n = n_probes * units_per_probe
    pids = np.repeat([f"pid{i:02d}" for i in range(n_probes)], units_per_probe)
    split = np.repeat(np.r_[np.zeros(16), np.ones(4), 2 * np.ones(4)].astype(np.int8), units_per_probe)
    waveforms = rng.normal(size=(n, *cfg.waveform_shape)).astype(np.float32)
    waveforms /= np.abs(waveforms).max(axis=(1, 2), keepdims=True)
    xyz = _positions(n, seed)
    pack = FAKE_CONTEXT.sample_context_numpy_m(xyz)
    ids = np.full(n, 315, dtype=np.int64)
    return UnitData(
        waveforms=waveforms,
        acgs=np.abs(rng.normal(size=(n, *cfg.acg_shape))).astype(np.float32),
        stpc=rng.normal(size=(n, *cfg.stpc_shape)).astype(np.float32),
        context=np.concatenate([pack["cell_pc"], pack["gene_pc"]], axis=1),
        xyz_m=xyz,
        pids=pids,
        cosmos_ids=ids,
        beryl_ids=ids,
        allen_ids=ids,
        waveform_features=rng.normal(size=(n, len(FEATURES))).astype(np.float32),
        waveform_feature_names=list(FEATURES),
        split=split,
    )


class TestUnitModelRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from ephysatlas.unit_level_encoder import Config, train_unit_model
        from ephysatlas.unit_level_encoder.pipeline import (
            basic_test,
            save_model_space_waveform_features,
        )
        from ephysatlas.unit_level_encoder.waveform_features import FEATURE_NAMES

        from ephys_atlas.release import write_unit_release

        cls.tmp = Path(tempfile.mkdtemp())
        cfg = Config(
            device="cpu",
            channel_model_revision="0.0.1",
            data_dir=cls.tmp.joinpath("data"),
            prepared_data_dir=cls.tmp.joinpath("data", "prepared"),
            model_dir=cls.tmp.joinpath("results", "training"),
            output_dir=cls.tmp.joinpath("results", "out"),
            waveform_shape=(4, 16),
            acg_shape=(2, 8),
            stpc_shape=(6,),
            modality_latent_dim=3,
            ae_epochs=2,
            ae_batch_size=64,
            eval_batch_size=128,
            n_types=3,
            max_subtypes=2,
            min_units_per_subtype=10,
            context_hidden_dim=16,
            context_weight_epochs=2,
            context_weight_batch_size=128,
        )
        assert FEATURES == list(FEATURE_NAMES)
        data = _synthetic_units(cfg)
        # The members readout uses features extracted from the (model-space) waveforms; give the
        # pipeline its cache so the synthetic waveforms need no spike-feature extraction.
        save_model_space_waveform_features(cfg, data.waveform_features, FEATURES)
        cls.bundle = train_unit_model(cfg, data=data)
        cls.metrics = basic_test(cls.bundle)

        context_dir = cls.tmp.joinpath("context")
        context_dir.mkdir()
        for name in ("agea_vol_pca.npy", "merfish_vol_pca.npy"):
            np.save(context_dir.joinpath(name), np.zeros((2, 2, 2, 2), np.float32))
        cls.release = cls.tmp.joinpath("results", "releases", "0.0.1_unit")
        cls.index = write_unit_release(
            cls.release,
            cls.bundle,
            context_dir=context_dir,
            release_tag="0.0.1",
            results={"summary": cls.metrics},
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _package(self):
        from ephysatlas.models.unit_encoder import UnitEncoder

        from ephys_atlas import publishing

        positions = pd.DataFrame(_positions(20, seed=7), columns=["x", "y", "z"])
        with (
            mock.patch.object(UnitEncoder, "_context_manager", lambda self: FAKE_CONTEXT),
            mock.patch.object(publishing, "atlas_positions", lambda n, seed=0: positions),
        ):
            return publishing.package_model(
                self.release, repo_id="int-brain-lab/ea-encoder-unit", revision="0.0.1"
            )

    def test_manifest_describes_the_model(self):
        from ephys_atlas import model_packaging

        index = self.index
        self.assertEqual(index["task"], model_packaging.TASK_UNIT_ENCODING)
        self.assertEqual(index["model_class"], "UnitAutoencoder")
        # The model version (its Hub tag); the data release of the cells aggregates it was
        # trained on; and the channel release its probe split and context volumes come from.
        from ephysatlas.data import CELLS_AGGREGATES_LABEL

        self.assertEqual(index["model_version"], "0.0.1")
        self.assertEqual(index["data_vintage"], CELLS_AGGREGATES_LABEL)
        self.assertNotIn("vintage", index)
        context = index["config"]["context"]
        self.assertEqual(context["source_model"], "int-brain-lab/ea-encoder-channel@0.0.1")
        self.assertNotIn("data_vintage", context)
        self.assertEqual(index["outputs"]["columns"], FEATURES)
        self.assertEqual(index["outputs"]["latent_dim"], 9)
        architecture = index["config"]["architecture"]
        self.assertEqual(architecture["n_types"], 3)
        self.assertEqual(architecture["n_subtypes"], self.bundle.mixture.n_subtypes)
        self.assertEqual(index["inputs"]["columns"], ["x", "y", "z"])
        self.assertEqual(index["training"]["testing_size"], 4)
        self.assertTrue(model_packaging.validate_artifacts(self.release, index))
        self.assertEqual(index["config"]["readout"]["method"], "members")
        for role in ("types", "subtypes", "subtype_parent", "type_weights", "subtype_weights", "members"):
            self.assertIn(role, index["artifacts"])
        self.assertTrue(self.metrics["sanity_checks"]["subtypes_inside_types"])

    def test_release_holds_statistics_split_and_results_but_no_unit_data(self):
        self.assertTrue(self.release.joinpath("preprocessing", "unit_stats.npz").exists())
        self.assertTrue(self.release.joinpath("results", "summary.json").exists())
        split = json.loads(self.release.joinpath("split.json").read_text())
        self.assertEqual(len(split["test_pids"]), 4)
        # Only fitted stages and the members readout; the recorded unit arrays stay on S3.
        published = {p.name for p in self.release.rglob("*")}
        for array in ("waveforms.npy", "acgs.npy", "stpc.npy", "ctx.npy", "xyz.npy", "pids.npy"):
            self.assertNotIn(array, published)
        # The released config is portable: no local paths, no device.
        config = json.loads(self.release.joinpath("config.json").read_text())
        for key in ("data_dir", "prepared_data_dir", "model_dir", "output_dir", "device"):
            self.assertNotIn(key, config)

    def test_packaged_release_loads_predicts_and_selftests(self):
        from ephysatlas import load_pretrained, model_registry
        from ephysatlas.models.unit_encoder import UnitEncoder

        self._package()
        self.assertTrue(model_registry.verify_checksums(self.release, missing_ok=False))
        self.assertIn("int-brain-lab/ea-encoder-unit", self.release.joinpath("README.md").read_text())
        with mock.patch.object(UnitEncoder, "_context_manager", lambda self: FAKE_CONTEXT):
            model = load_pretrained(self.release, device="cpu")
            self.assertIsInstance(model, UnitEncoder)
            self.assertTrue(model.selftest())
            positions = pd.read_parquet(self.release.joinpath("example", "positions_sample.parquet"))
            out = model.predict(positions)
            weights = model.mixture_weights(positions).to_numpy()
            draws = model.sample(positions.iloc[:2], n_samples=8)
        self.assertEqual(list(out.columns), [f"pred_{f}" for f in FEATURES])
        # predict() mixes the local sub-type weights with each sub-type's member means.
        expected = weights @ model.readout.means.astype(np.float64)
        np.testing.assert_allclose(out.to_numpy(), expected, rtol=1e-5, atol=1e-5)
        # sample() draws real training units, each from a sub-type of its type.
        self.assertEqual(len(draws), 16)
        self.assertTrue(np.isin(draws["spike_width_secs"], model.readout.features[:, 5]).all())
        np.testing.assert_array_equal(model.mixture.parent[draws["subtype"]], draws["type"])


if __name__ == "__main__":
    unittest.main()
