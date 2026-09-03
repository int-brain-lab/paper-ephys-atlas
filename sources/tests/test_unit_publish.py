"""End-to-end packaging of a unit encoder through the publish script (no upload).

Tests ``scripts/publish_model_to_hf.py`` on the unit-encoder path: a tiny random-init model in the
canonical layout is packaged as a subprocess (a fresh process that loads torch, never xgboost).
The public wrapper's own mechanics are tested in ``ibleatools`` (``tests/test_unit_encoder.py``);
this file tests the publish tooling, so it lives with that tooling.

IMPORTANT -- run this file in its own process::

    pytest sources/tests/test_unit_publish.py
"""

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


def setUpModule():
    if "xgboost" in sys.modules:
        raise RuntimeError(
            "xgboost is already imported in this process; loading torch as well segfaults on "
            "macOS arm64. Run this file in its own pytest process."
        )


class TestUnitPublishPackaging(unittest.TestCase):
    """End-to-end packaging of a unit encoder through the publish script (no upload).

    Self-contained: a tiny random-init model in the canonical layout is packaged as a subprocess
    (a fresh process that loads torch, never xgboost). Verifies the whole unit path -- manifest
    with a latent output and an S3 data_source, unit card, encode golden + selftest, checksums --
    and, critically, that the recorded dataset is NOT shipped (weights only).
    """

    LATENT = 32
    N_COMPONENTS = 4
    CONTEXT_DIM = 14

    def setUp(self):
        import joblib
        import torch
        from sklearn.preprocessing import StandardScaler

        from ephysatlas.unit_level_encoder.config import Config
        from ephysatlas.unit_level_encoder.gmm_models import PointTransformerGMM
        from ephysatlas.unit_level_encoder.model import MultimodalAutoencoder

        self.repo_root = Path(__file__).resolve().parents[1]
        self.tmp = Path(tempfile.mkdtemp())
        self.stage = self.tmp.joinpath("2026_W26_unit")
        self.stage.mkdir(parents=True)

        torch.manual_seed(0)
        cfg = Config(device="cpu")
        cfg.shared_latent_dim = self.LATENT
        cfg.gmm_components = self.N_COMPONENTS
        from dataclasses import asdict

        ae = MultimodalAutoencoder(cfg).eval()
        torch.save(
            {"model_state_dict": ae.state_dict(), "config": asdict(cfg)},
            self.stage.joinpath("autoencoder.pt"),
        )
        gmm = PointTransformerGMM(self.LATENT, self.CONTEXT_DIM, self.N_COMPONENTS, cfg).eval()
        torch.save(
            {
                "model_state_dict": gmm.state_dict(),
                "config": asdict(cfg),
                "latent_dim": self.LATENT,
                "context_dim": self.CONTEXT_DIM,
                "n_components": self.N_COMPONENTS,
            },
            self.stage.joinpath("point_transformer_gmm.pt"),
        )
        joblib.dump(
            StandardScaler().fit(np.random.RandomState(0).randn(64, self.LATENT)),
            self.stage.joinpath("shared_latent_scaler.joblib"),
        )
        joblib.dump({"placeholder": True}, self.stage.joinpath("unconditional_gmm_train_only.joblib"))
        # The trainer writes the manifest directly (no meta.yaml); publish reads it as-is. Mirror
        # that here so this exercises the real publish path.
        import ephysatlas.model_registry as model_registry

        model_registry.write_manifest(
            self.stage,
            {
                "VINTAGE": "2026_W26",
                "MODEL_CLASS": "MultimodalAutoencoder",
                "LATENT_DIM": self.LATENT,
                "GMM_COMPONENTS": self.N_COMPONENTS,
                "PROJECT": "ibl_neuropixel_brainwide_01",
            },
            task=model_registry.TASK_UNIT_ENCODING,
            method="gmm",
        )

        # A small prepared-arrays directory, the example's unit source.
        self.arrays = self.tmp.joinpath("arrays")
        self.arrays.mkdir()
        rng = np.random.RandomState(1)
        np.save(self.arrays.joinpath("waveforms.npy"), rng.randn(40, 20, 128).astype(np.float32))
        np.save(self.arrays.joinpath("acgs.npy"), np.abs(rng.randn(40, 10, 201)).astype(np.float32))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self):
        import subprocess

        return subprocess.run(
            [
                sys.executable,
                str(self.repo_root.joinpath("scripts", "publish_model_to_hf.py")),
                "--model-dir",
                str(self.stage),
                "--features",
                str(self.arrays),
                "--method",
                "unit",
                "--n-example-channels",
                "16",
            ],
            capture_output=True,
            text=True,
            cwd=str(self.repo_root),
        )

    def test_packaging_ships_weights_only_and_selftests(self):
        import json

        import ephysatlas.model_registry as model_registry

        result = self._run()
        self.assertEqual(result.returncode, 0, msg=result.stderr[-3000:])
        idx = json.loads(self.stage.joinpath("ephysatlas_model.json").read_text())
        self.assertEqual(idx["task"], model_registry.TASK_UNIT_ENCODING)
        self.assertEqual(idx["outputs"]["kind"], "latent")
        self.assertTrue(idx["data_source"]["requires_one"])
        # The recorded dataset must NOT be an artifact -- weights only.
        joined = " ".join(str(v) for v in idx["artifacts"].values())
        self.assertNotIn("waveforms", joined)
        self.assertNotIn("acgs", joined)
        # Encode golden + a passing selftest (logged), and checksums covering it all.
        self.assertTrue(self.stage.joinpath("example", "units_sample.npz").exists())
        self.assertIn("selftest passed", result.stderr)
        self.assertTrue(model_registry.verify_checksums(self.stage, missing_ok=False))


if __name__ == "__main__":
    unittest.main()
