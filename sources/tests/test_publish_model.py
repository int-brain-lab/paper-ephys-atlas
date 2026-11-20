"""Tests for ``scripts/publish_model_to_hf.py`` -- the HF release/packaging tooling.

Packaging only -- no ``--upload``, no token, no network. Covers the region classifier, the
spatial-encoder card / index resolution, and (where the real data lives) the end-to-end spatial
encoder path. The registry functions these build on (``write_manifest`` etc.) are tested in
``ibleatools`` (``tests/test_model_registry.py``); this file tests the publish script that lives
here alongside the training scripts.

``_make_model_dir`` mirrors the fixture in ``ibleatools`` -- a tiny synthetic xgboost model saved
through the public ``release.save_model`` + ``model_registry`` API -- duplicated here so
this file stands alone.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from ephys_atlas import model_packaging, publishing, release
from ephysatlas import model_registry
from xgboost import XGBClassifier

# Real Cosmos region ids, so the acronym lookup resolves.
CLASSES = [315, 549, 997]  # Isocortex, TH, root
# A handful of real feature names, two of which carry a transform in the schema.
FEATURES = ["rms_ap", "rms_lf", "psd_delta", "psd_theta", "spike_count"]


def _make_model_dir(path_models: Path, n_folds: int = 2) -> Path:
    """Train and save a tiny synthetic model with folds, and build its manifest."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(90, len(FEATURES)))
    # Balanced and deterministic, so every held-out block still contains all classes and each
    # fold model emits the full class vector.
    y = np.tile(np.arange(len(CLASSES)), 90 // len(CLASSES))
    meta_template = dict(
        RANDOM_SEED=42,
        MODEL_VERSION="0.0.1",
        DATA_VINTAGE="2026_W32",
        REGION_MAP="Cosmos",
        FEATURES=FEATURES,
        CLASSES=CLASSES,
        ACCURACY=0.5,
        TRAINING=dict(training_size=10, testing_size=2),
    )

    def _fit(keep=None):
        """Fit on all rows, or on everything outside one held-out block (a real fold)."""
        mask = np.ones(len(y), bool) if keep is None else keep
        clf = XGBClassifier(n_estimators=2, max_depth=2)
        clf.fit(x[mask], y[mask])
        return clf

    # The global model sees every row; each fold holds one block out. That is what makes the
    # ensemble and the global model genuinely different estimators, as in production. save_model
    # stamps MODEL_CLASS onto the dict it is handed, so keep that dict to feed write_manifest.
    global_meta = dict(meta_template)
    path_model = release.save_model(
        path_models, _fit(), global_meta, identifier="test"
    )
    block = len(y) // n_folds
    for i in range(n_folds):
        keep = np.ones(len(y), bool)
        keep[i * block : (i + 1) * block] = False
        release.save_model(
            path_models,
            _fit(keep),
            dict(meta_template),
            subfolder=f"FOLD{i:02d}",
            identifier="test",
        )
    # save_model writes folds beside the global model; move them under folds/ as the
    # training scripts do, so the fold-discovery path is what production sees.
    folds = path_model.joinpath("folds")
    folds.mkdir(exist_ok=True)
    for i in range(n_folds):
        shutil.move(str(path_model.joinpath(f"FOLD{i:02d}")), str(folds.joinpath(f"FOLD{i:02d}")))
    # The training script writes the manifest directly from the in-memory meta; no meta.yaml.
    model_packaging.write_manifest(path_model, global_meta)
    # Every published model ships checksums.json, and the load path now requires it; write them so
    # the fixture is a faithful, loadable release.
    model_packaging.write_checksums(path_model)
    return path_model


def _load_publish_script():
    """Import ``scripts/publish_model_to_hf.py`` as a module (it is a script, not a package)."""
    import importlib.util

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root.joinpath("scripts", "publish_model_to_hf.py")
    spec = importlib.util.spec_from_file_location("publish_model_to_hf", script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_encoder_dir(path_models: Path) -> Path:
    """Write a minimal spatial-encoder directory (manifest only) from an in-memory meta dict.

    No weights or volumes are needed: ``write_manifest`` records only the artifacts that
    exist, and the card renders purely from manifest fields -- so this exercises card
    generation without importing torch.
    """
    path_model = path_models.joinpath("2026_W26_encoder")
    path_model.mkdir(parents=True)
    meta = dict(
        RANDOM_SEED=42,
        MODEL_VERSION="0.0.1",
        DATA_VINTAGE="2026_W26",
        MODEL_CLASS="NeighborInpaintingModel",
        FEATURES=FEATURES,
        D_MODEL=128,
        NHEAD=8,
        DEPTH=2,
        DROP=0.1,
        F_CTX=100,
        RADIUS_UM=600.0,
        M_MAX=64,
        ALLOW_SAME_PROBE=False,
    )
    model_packaging.write_manifest(path_model, meta, method="inpainting")
    return path_model


def _make_unit_dir(path_models: Path) -> Path:
    """Write a minimal unit-encoder directory (manifest only) from an in-memory meta dict.

    Manifest-only, like ``_make_encoder_dir``: the unit card renders purely from manifest
    fields, so this covers the third family's card without importing torch (which cannot share
    a process with the xgboost this file imports).
    """
    path_model = path_models.joinpath("2026_W42_unit")
    path_model.mkdir(parents=True)
    meta = dict(
        RANDOM_SEED=0,
        MODEL_VERSION="0.0.1",
        DATA_VINTAGE="2026_W42",
        CHANNEL_MODEL="int-brain-lab/ea-encoder-channel@0.0.1",
        MODEL_CLASS="UnitAutoencoder",
        FEATURES=["depolarisation_slope", "tip_val", "polarity"],
        LATENT_DIM=60,
        N_TYPES=30,
        N_SUBTYPES=300,
        MAX_SUBTYPES=10,
        PROJECT="ibl_neuropixel_brainwide_01",
    )
    model_packaging.write_manifest(
        path_model, meta, task=model_packaging.TASK_UNIT_ENCODING, method="hierarchical_gmm"
    )
    return path_model


class TestPublishScriptPackaging(unittest.TestCase):
    """The packaging path of ``scripts/publish_model_to_hf.py``, which no test invoked.

    Everything asserted here is an *ordering* invariant of the script rather than of the
    functions it calls, so it cannot be covered by testing those functions directly. Packaging
    only -- no ``--upload``, no token, no network.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_model_dir(self.tmp)
        self.repo_root = Path(__file__).resolve().parents[1]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self):
        import subprocess
        import sys

        return subprocess.run(
            [
                sys.executable,
                str(self.repo_root.joinpath("scripts", "publish_model_to_hf.py")),
                "--model-dir",
                str(self.path_model),
            ],
            capture_output=True,
            text=True,
            cwd=str(self.repo_root),
        )

    def test_packaging_writes_checksums_that_cover_the_manifest(self):
        result = self._run()
        self.assertEqual(result.returncode, 0, msg=result.stderr[-2000:])
        checksum_file = self.path_model.joinpath(model_registry.MODEL_CHECKSUM_FILE)
        self.assertTrue(checksum_file.exists())
        paths = [e["path"] for e in json.loads(checksum_file.read_text())["files"]]
        # Written last, so the manifest the script just generated is inside the digest set.
        self.assertIn(model_registry.MODEL_MANIFEST_FILE, paths)
        self.assertTrue(model_registry.verify_checksums(self.path_model))

    def test_packaging_refuses_a_model_whose_artifacts_are_missing(self):
        # The pre-upload gate: better to fail here than to publish a repository that only breaks
        # once a stranger loads it.
        self.path_model.joinpath("model.ubj").unlink()
        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("model.ubj", result.stderr)

    def test_packaging_does_not_upload(self):
        result = self._run()
        self.assertEqual(result.returncode, 0, msg=result.stderr[-2000:])
        self.assertIn("packaging only", result.stderr)


class TestRevisionIsTheModelVersion(unittest.TestCase):
    """A model is published under the Hub tag its manifest names as ``model_version``."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_model_dir(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_packaging_under_another_tag_is_refused(self):
        with self.assertRaises(ValueError):
            publishing.package_model(self.path_model, revision="0.0.2")

    def test_publishing_under_another_tag_is_refused(self):
        # Refused before anything is uploaded: no token, no network.
        with self.assertRaises(ValueError):
            publishing.publish_model(self.path_model, repo_id="org/repo", revision="0.0.2")


class TestEncoderCard(unittest.TestCase):
    """``write_card`` must render a spatial-encoder card, not raise NotImplementedError.

    The classifier template quotes region accuracy and a class count, which the encoder has
    none of; the encoder needs its own card stating the position->features inversion, the
    neighbour bank and context volumes it ships, the first-run Allen download, and that
    neighbour selection is deterministic nearest-M rather than the training-time random subset.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_encoder_dir(self.tmp)
        self.index = model_registry.read_manifest(self.path_model)
        self.script = _load_publish_script()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_encoder_card_renders_without_raising(self):
        self.script.write_card(
            self.path_model, self.index, "int-brain-lab/ea-encoder-channel", "0.0.1"
        )
        self.assertTrue(self.path_model.joinpath("README.md").exists())
        self.assertTrue(self.path_model.joinpath("LICENSE").exists())

    def test_encoder_card_states_the_defining_facts(self):
        self.script.write_card(
            self.path_model, self.index, "int-brain-lab/ea-encoder-channel", "0.0.1"
        )
        card = self.path_model.joinpath("README.md").read_text().lower()
        # The inversion that defines this family: input is a position, output is features.
        self.assertIn("position", card)
        # The runtime artifacts a stranger must download alongside the weights.
        self.assertTrue("neighbor" in card or "neighbour" in card)
        self.assertIn("allen", card)  # the first-run public volume download
        self.assertIn("nearest", card)  # deterministic selection, not the random subset
        self.assertIn("load_pretrained", card)
        self.assertIn("2026_w26", card)  # the vintage
        # Must not carry the classifier's output contract.
        self.assertNotIn("predicted_acronym", card)

    def test_classifier_card_still_renders(self):
        # The task dispatch must not have broken the region-classifier path.
        path_clf = _make_model_dir(self.tmp)
        idx = model_registry.read_manifest(path_clf)
        self.script.write_card(
            path_clf, idx, "int-brain-lab/ea-decoder-channel-xgboost", "0.0.1"
        )
        self.assertIn("predicted_acronym", path_clf.joinpath("README.md").read_text())


class TestCardTemplates(unittest.TestCase):
    """The card prose lives in ``ephys_atlas/model_cards/<task>.md``, one file per task.

    Splitting the templates out of the script introduced two failure modes that did not exist
    while they were string literals: a renderer registered with no template file beside it, and
    a template naming a placeholder its renderer does not supply. Both would otherwise surface
    only when someone published -- the second as a card containing a literal ``{n_folds}``.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.script = _load_publish_script()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_every_registered_task_has_a_template_file(self):
        missing = [
            task
            for task in self.script.CARD_RENDERERS
            if not publishing._CARD_DIR.joinpath(f"{task}.md").exists()
        ]
        self.assertEqual(missing, [], f"registered with no template: {missing}")

    def test_every_family_card_renders_from_its_template(self):
        # Renders all three so a template placeholder with no matching value raises KeyError
        # here rather than shipping a card with the braces still in it. Each family is built
        # manifest-only, so no torch is imported.
        for build, repo in (
            (_make_model_dir, "int-brain-lab/ea-decoder-channel-xgboost"),
            (_make_encoder_dir, "int-brain-lab/ea-encoder-channel"),
            (_make_unit_dir, "int-brain-lab/ea-encoder-unit"),
        ):
            with self.subTest(builder=build.__name__):
                path_model = build(self.tmp)
                index = model_registry.read_manifest(path_model)
                self.script.write_card(path_model, index, repo, index["model_version"])
                card = path_model.joinpath("README.md").read_text()
                # The YAML frontmatter the Hub reads for licence and tags.
                self.assertTrue(card.startswith("---\n"), card[:40])
                self.assertIn("license: cc-by-4.0", card)
                self.assertIn(index["model_version"], card)
                self.assertIn(index["data_vintage"], card)
                shutil.rmtree(path_model)

    def test_an_unregistered_task_raises_not_implemented(self):
        # A card states family-specific claims, so a new family must supply its own rather than
        # silently borrow another's and misdescribe itself.
        with self.assertRaises(NotImplementedError) as ctx:
            self.script.write_card(self.tmp, {"task": "brand-new-task"}, "org/repo", "main")
        self.assertIn("brand-new-task", str(ctx.exception))

    def test_a_registered_task_whose_template_is_absent_raises(self):
        # Distinct from the unregistered case above: the renderer exists, the Markdown does not.
        task = model_packaging.TASK_SPATIAL_ENCODING
        values = self.script.CARD_RENDERERS[task](
            model_registry.read_manifest(_make_encoder_dir(self.tmp)), "org/repo", "main"
        )
        # The templates ship with ephys_atlas.publishing, which the script re-exports.
        original = publishing._CARD_DIR
        publishing._CARD_DIR = self.tmp.joinpath("no_templates_here")
        try:
            with self.assertRaises(FileNotFoundError) as ctx:
                self.script._render_card(task, values)
        finally:
            publishing._CARD_DIR = original
        self.assertIn(f"{task}.md", str(ctx.exception))


class TestResolveIndex(unittest.TestCase):
    """publish reads a directly-written manifest and nothing else.

    Every producer (the training scripts and the repackage tool) writes ``ephysatlas_model.json``
    as the single source of truth and emits no ``meta.yaml``, so ``_resolve_index`` reads the
    manifest; a directory without one is not a publishable model. There is no ``meta.yaml``
    fallback any more (``build_model_index`` was removed with it).
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.script = _load_publish_script()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_reads_the_manifest(self):
        # The layout every producer writes: a manifest on disk, no meta.yaml alongside it.
        path_model = _make_encoder_dir(self.tmp)
        self.assertFalse(path_model.joinpath("meta.yaml").exists())
        index = self.script._resolve_index(path_model, method="transformer")
        self.assertEqual(index["task"], model_packaging.TASK_SPATIAL_ENCODING)

    def test_meta_yaml_only_is_rejected(self):
        # A legacy meta.yaml-only directory is not publishable: publish requires a manifest,
        # which the training/ scripts (or the repackage tool) must have written.
        import yaml

        path_model = self.tmp.joinpath("legacy")
        path_model.mkdir()
        path_model.joinpath("meta.yaml").write_text(
            yaml.safe_dump(dict(MODEL_CLASS="NeighborInpaintingModel", FEATURES=FEATURES))
        )
        self.assertFalse(path_model.joinpath(model_registry.MODEL_MANIFEST_FILE).exists())
        with self.assertRaises(FileNotFoundError):
            self.script._resolve_index(path_model, method="transformer")

    def test_errors_when_neither_present(self):
        empty = self.tmp.joinpath("empty")
        empty.mkdir()
        with self.assertRaises(FileNotFoundError):
            self.script._resolve_index(empty, method="transformer")


_W26 = Path.home().joinpath("ea_active", "2026_W26", "agg_full")
_SE_SOURCE = Path.home().joinpath("Downloads", "SE_model")
_ENCODER_FILES = ("SE_model.pth", "agea_vol_pca.npy", "merfish_vol_pca.npy", "meta.yaml")
_HAVE_ENCODER_DATA = (
    _W26.joinpath("raw_ephys_features_denoised.pqt").exists()
    and _W26.joinpath("channels.pqt").exists()
    and all(_SE_SOURCE.joinpath(n).exists() for n in _ENCODER_FILES)
)


@unittest.skipUnless(_HAVE_ENCODER_DATA, "needs local W26 features and the SE_model source")
class TestEncoderPublishPackaging(unittest.TestCase):
    """End-to-end packaging of a spatial encoder through the publish script (no upload).

    Runs the script as a subprocess -- a fresh process that loads torch but never xgboost, so it
    is safe here even though this file imports xgboost at module scope. The neighbour bank and
    manifest are now written at *training* time, not by publish, so ``setUp`` builds them first (in
    its own torch-only subprocess, for the same reason). This test then exercises the packaging
    path publish still owns: render the encoder card, write the golden example, self-test, and
    checksum -- and it must *not* rebuild the bank. Only runs where the real data lives.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = self.tmp.joinpath("2026_W26_encoder")
        self.path_model.mkdir()
        for name in _ENCODER_FILES:
            shutil.copy2(_SE_SOURCE.joinpath(name), self.path_model.joinpath(name))
        self.repo_root = Path(__file__).resolve().parents[1]
        self._build_training_output()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _build_training_output(self):
        """Write the manifest + neighbour bank the trainer now emits, out-of-process.

        build_neighbor_bank imports torch, which segfaults alongside the module-scope xgboost in
        this file; so this is done in a subprocess, exactly as publish is. Mirrors what
        ``scripts/run_channel_model.py`` does at the end of a training run.
        """
        import subprocess
        import sys

        script = (
            "import sys; from pathlib import Path; import pandas as pd; "
            "import ephys_atlas.model_packaging as mr; "
            "from ephysatlas.models.encoder_inpainting import build_neighbor_bank; "
            "pm=Path(sys.argv[1]); w26=Path(sys.argv[2]); "
            "meta=__import__('yaml').safe_load(pm.joinpath('meta.yaml').read_text()); "
            "idx=mr.write_manifest(pm, meta, method='transformer'); "
            "cols=idx['outputs']['columns']; "
            "feats=pd.read_parquet(w26/'raw_ephys_features_denoised.pqt'); "
            "chans=pd.read_parquet(w26/'channels.pqt'); "
            "df=feats.join(chans.loc[:, ['x','y','z']], how='inner')"
            ".dropna(subset=['x','y','z']+list(cols)); "
            "build_neighbor_bank(pm, df, idx); "
            "mr.write_manifest(pm, meta, method='transformer')"
        )
        r = subprocess.run(
            [sys.executable, "-c", script, str(self.path_model), str(_W26)],
            capture_output=True,
            text=True,
            cwd=str(self.repo_root),
        )
        self.assertEqual(r.returncode, 0, msg=r.stderr[-3000:])
        # Sanity: the training output already carries a recorded bank.
        self.assertTrue(self.path_model.joinpath("neighbor_bank.npz").exists())

    def _run(self):
        import subprocess
        import sys

        return subprocess.run(
            [
                sys.executable,
                str(self.repo_root.joinpath("scripts", "publish_model_to_hf.py")),
                "--model-dir",
                str(self.path_model),
                "--features",
                str(_W26),
                "--method",
                "transformer",
                "--n-example-channels",
                "32",
            ],
            capture_output=True,
            text=True,
            cwd=str(self.repo_root),
        )

    def test_packaging_cards_examples_and_selftests_without_rebuilding_bank(self):
        # The bank was written by the training step; capture it so we can prove publish left it be.
        bank = self.path_model.joinpath("neighbor_bank.npz")
        bank_mtime = bank.stat().st_mtime_ns

        result = self._run()
        self.assertEqual(result.returncode, 0, msg=result.stderr[-3000:])
        # The bank a stranger cannot recompute is shipped and recorded -- and publish did not touch it.
        self.assertTrue(bank.exists())
        self.assertEqual(bank.stat().st_mtime_ns, bank_mtime)
        idx = model_registry.read_manifest(self.path_model)
        self.assertEqual(idx["task"], model_packaging.TASK_SPATIAL_ENCODING)
        self.assertEqual(idx["artifacts"]["neighbor_bank"], "neighbor_bank.npz")
        # The encoder card, not the classifier's.
        card = self.path_model.joinpath("README.md").read_text()
        self.assertIn("spatial encoder", card)
        self.assertNotIn("predicted_acronym", card)
        # Golden example, a passing selftest (logged), and checksums that cover it all.
        self.assertTrue(
            self.path_model.joinpath("example", "features_sample.parquet").exists()
        )
        self.assertIn("selftest passed", result.stderr)
        self.assertTrue(model_registry.verify_checksums(self.path_model, missing_ok=False))


if __name__ == "__main__":
    unittest.main()
