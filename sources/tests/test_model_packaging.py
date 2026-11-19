"""Unit tests for the packaging half of the model split: :mod:`ephys_atlas.model_packaging`
and :mod:`ephys_atlas.release`.

These moved out of ibleatools when the public package was slimmed to load/predict only. They
cover the *writer* side -- manifest assembly, the per-file ``checksums.json``, the cross-validation
``split.json``, artifact validation and the Hub upload sequence -- with the fine-grained failure
modes the training/publish integration tests do not exercise. All offline: a tiny synthetic model
is trained and packaged, and the Hugging Face API is stubbed.

The load-side verifier (``ephysatlas.model_registry.verify_checksums``) and its checksum edge
cases are tested in ibleatools; here we only check that what the writer produces is well-formed
and round-trips through that verifier.

xgboost is imported at module scope (the region model needs it); run this file in its own process,
never alongside a torch test, on macOS arm64.
"""

import json
import shutil
import tempfile
import unittest
import uuid
from pathlib import Path

import numpy as np
from ephys_atlas import model_packaging, release
from ephysatlas import model_registry
from iblutil.io import hashfile
from xgboost import XGBClassifier

# Real Cosmos region ids, so the acronym lookup resolves.
CLASSES = [315, 549, 997]  # Isocortex, TH, root
# A handful of real feature names, two of which carry a transform in the schema.
FEATURES = ["rms_ap", "rms_lf", "psd_delta", "psd_theta", "spike_count"]


def _make_model_dir(path_models: Path, n_folds: int = 2) -> Path:
    """Train and save a tiny synthetic model with folds, and build its manifest + checksums."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=(90, len(FEATURES)))
    # Balanced and deterministic, so every held-out block still contains all classes and each
    # fold model emits the full class vector.
    y = np.tile(np.arange(len(CLASSES)), 90 // len(CLASSES))
    meta_template = {
        "RANDOM_SEED": 42,
        "MODEL_VERSION": "0.0.1",
        "DATA_VINTAGE": "2026_W32",
        "REGION_MAP": "Cosmos",
        "FEATURES": FEATURES,
        "CLASSES": CLASSES,
        "ACCURACY": 0.5,
        "TRAINING": {"training_size": 10, "testing_size": 2},
    }

    def _fit(keep=None):
        """Fit on all rows, or on everything outside one held-out block (a real fold)."""
        mask = np.ones(len(y), bool) if keep is None else keep
        clf = XGBClassifier(n_estimators=2, max_depth=2)
        clf.fit(x[mask], y[mask])
        return clf

    # The global model sees every row; each fold holds one block out. save_model stamps MODEL_CLASS
    # onto the dict it is handed, so keep that dict to feed write_manifest.
    global_meta = dict(meta_template)
    path_model = release.save_model(path_models, _fit(), global_meta, identifier="test")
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
    # save_model writes folds beside the global model; move them under folds/ as the training
    # scripts do, so the fold-discovery path is what production sees.
    folds = path_model.joinpath("folds")
    folds.mkdir(exist_ok=True)
    for i in range(n_folds):
        shutil.move(
            str(path_model.joinpath(f"FOLD{i:02d}")),
            str(folds.joinpath(f"FOLD{i:02d}")),
        )
    model_packaging.write_manifest(path_model, global_meta)
    model_packaging.write_checksums(path_model)
    return path_model


def _region_meta() -> dict:
    """The UPPER_CASE meta dict for the synthetic region model, as ``save_model`` stamps it."""
    return {
        "RANDOM_SEED": 42,
        "MODEL_VERSION": "0.0.1",
        "DATA_VINTAGE": "2026_W32",
        "REGION_MAP": "Cosmos",
        "FEATURES": FEATURES,
        "CLASSES": CLASSES,
        "ACCURACY": 0.5,
        "TRAINING": {"training_size": 10, "testing_size": 2},
        "MODEL_CLASS": "xgboost.sklearn.XGBClassifier",
    }


class TestWriteManifestDispatch(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_model_dir(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_unknown_model_class_cannot_infer_task(self):
        meta = _region_meta()
        meta["MODEL_CLASS"] = "some.other.Model"
        with self.assertRaises(ValueError):
            model_packaging.write_manifest(self.path_model, meta)

    def test_unregistered_task_raises(self):
        # "spatial-encoding" is a registered task, so this needs a genuinely unknown one.
        with self.assertRaises(ValueError) as ctx:
            model_packaging.write_manifest(
                self.path_model, _region_meta(), task="cell-mixture"
            )
        self.assertIn("cell-mixture", str(ctx.exception))

    def test_the_registered_tasks_are_the_ones_with_builders(self):
        self.assertEqual(
            sorted(model_packaging.TASK_BUILDERS),
            [
                model_packaging.TASK_REGION_CLASSIFICATION,
                model_packaging.TASK_SPATIAL_ENCODING,
                model_packaging.TASK_UNIT_ENCODING,
            ],
        )

    def test_split_is_recorded_as_an_artifact_only_when_present(self):
        # A model packaged without a published split must not claim one -- validate_artifacts
        # would then look for a file that was never written.
        index = model_packaging.write_manifest(self.path_model, _region_meta())
        self.assertNotIn("split", index["artifacts"])

        pids = [str(uuid.uuid4()) for _ in range(4)]
        model_packaging.write_split(
            self.path_model, pids, np.floor(np.arange(4) / 4 * 2), n_folds=2
        )
        index = model_packaging.write_manifest(self.path_model, _region_meta())
        self.assertEqual(index["artifacts"]["split"], model_packaging.MODEL_SPLIT_FILE)
        self.assertTrue(model_packaging.validate_artifacts(self.path_model, index))


class TestWriteManifest(unittest.TestCase):
    """``write_manifest`` is the pure assembler: it builds the manifest from an in-memory meta
    dict, reading no ``meta.yaml`` off disk. Every producer (the training scripts, the repackage
    tool) calls it directly.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_model_dir(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_write_manifest_reads_no_meta_yaml(self):
        # The whole point: training hands write_manifest the values directly, with no meta.yaml
        # on disk at all (save_model writes none).
        self.path_model.joinpath(model_registry.MODEL_MANIFEST_FILE).unlink()
        index = model_packaging.write_manifest(self.path_model, _region_meta())
        self.assertEqual(index["task"], model_packaging.TASK_REGION_CLASSIFICATION)
        self.assertEqual(index["model_class"], "xgboost.sklearn.XGBClassifier")
        written = json.loads(
            self.path_model.joinpath(model_registry.MODEL_MANIFEST_FILE).read_text()
        )
        self.assertEqual(written, index)


class TestManifestContent(unittest.TestCase):
    """The manifest write_manifest produces -- the shared core, the task blocks, and the optional
    fields that must be recorded only when given.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_model_dir(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_manifest_core_and_task_block(self):
        index = json.loads(
            self.path_model.joinpath(model_registry.MODEL_MANIFEST_FILE).read_text()
        )
        # shared core: identifies the family and where the weights live
        self.assertEqual(index["task"], model_packaging.TASK_REGION_CLASSIFICATION)
        self.assertEqual(index["model_class"], "xgboost.sklearn.XGBClassifier")
        self.assertEqual(index["artifacts"]["weights"], "model.ubj")
        self.assertEqual(index["artifacts"]["folds"], ["FOLD00", "FOLD01"])
        self.assertEqual(index["training"]["random_seed"], 42)
        self.assertIsNotNone(index["environment"]["xgboost"])
        # granularity, and the inputs/outputs blocks
        self.assertEqual(index["granularity"], "channel")
        self.assertEqual(index["inputs"]["index"], ["pid", "channel"])
        self.assertEqual(index["inputs"]["features"], FEATURES)
        self.assertEqual(index["outputs"]["kind"], "categorical")
        self.assertIn("predicted_acronym", index["outputs"]["columns"])
        # task-specific config
        config = index["config"]
        self.assertEqual(config["classes"], CLASSES)
        self.assertEqual(len(config["class_acronyms"]), len(CLASSES))
        self.assertEqual(config["region_map"], "Cosmos")

    def test_manifest_names_the_model_version_and_the_data_vintage(self):
        index = json.loads(
            self.path_model.joinpath(model_registry.MODEL_MANIFEST_FILE).read_text()
        )
        self.assertEqual(index["model_version"], "0.0.1")
        self.assertEqual(index["data_vintage"], "2026_W32")
        self.assertNotIn("vintage", index)

    def test_versions_in_the_wrong_format_are_refused(self):
        # A data week as the model version, or a version as the data release, is the mix-up the
        # two keys exist to prevent.
        for key, value in (("MODEL_VERSION", "2026_W32"), ("DATA_VINTAGE", "0.0.1")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                model_packaging.write_manifest(
                    self.path_model, {**_region_meta(), key: value}
                )

    def test_method_and_compatibility_recorded_only_when_given(self):
        # Omitted rather than guessed: an unverified probe-compatibility claim in a public
        # manifest is the silent failure the field exists to prevent.
        index = model_packaging.write_manifest(self.path_model, _region_meta())
        self.assertNotIn("method", index)
        self.assertNotIn("compatibility", index)
        index = model_packaging.write_manifest(
            self.path_model,
            _region_meta(),
            method="xgboost",
            compatibility={"probe": ["NP1"]},
        )
        self.assertEqual(index["method"], "xgboost")
        self.assertEqual(index["compatibility"]["probe"], ["NP1"])

    def test_method_is_independent_of_model_class(self):
        # model_class is the implementation used for dispatch; method is the stable semantic
        # label. Two methods can share one model_class.
        index = model_packaging.write_manifest(
            self.path_model, _region_meta(), method="xgboost"
        )
        self.assertEqual(index["model_class"], "xgboost.sklearn.XGBClassifier")
        self.assertEqual(index["method"], "xgboost")
        self.assertNotEqual(index["method"], index["model_class"])

    def test_manifest_records_the_feature_order_digest(self):
        # The estimator consumes the feature matrix positionally, so the ordered list is hashed
        # (the load path recomputes the digest to catch a reordered list).
        index = json.loads(
            self.path_model.joinpath(model_registry.MODEL_MANIFEST_FILE).read_text()
        )
        self.assertEqual(
            index["inputs"]["feature_order_sha256"],
            model_registry.feature_order_sha256(FEATURES),
        )
        self.assertEqual(index["inputs"]["features"], FEATURES)

    def test_artifacts_come_from_the_task_builder(self):
        # `artifacts` lives in the task block, not the shared core, so a second family can declare
        # different roles.
        index = model_packaging.write_manifest(self.path_model, _region_meta())
        self.assertEqual(index["artifacts"]["weights"], "model.ubj")
        self.assertEqual(index["artifacts"]["folds"], ["FOLD00", "FOLD01"])
        blocks = model_packaging._blocks_region_classification(
            {"CLASSES": CLASSES, "FEATURES": FEATURES, "REGION_MAP": "Cosmos"},
            self.path_model,
        )
        self.assertIn("artifacts", blocks)

    def test_unit_class_maps_to_unit_task(self):
        # The manifest carries the bare class name; MODEL_CLASS_TASKS infers the task from it.
        self.assertEqual(
            model_packaging.MODEL_CLASS_TASKS["UnitAutoencoder"],
            model_packaging.TASK_UNIT_ENCODING,
        )


class TestChecksumsWrite(unittest.TestCase):
    """``checksums.json`` records a per-file digest so a truncated download or a file silently
    dropped at publish surfaces loudly on load rather than as a confusing later error. Here we
    test the *writer*; the verifier lives in ibleatools.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_model_dir(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _entries(self):
        payload = json.loads(
            self.path_model.joinpath(model_registry.MODEL_CHECKSUM_FILE).read_text()
        )
        return payload, [e["path"] for e in payload["files"]]

    def test_write_covers_every_file_except_the_checksum_file_itself(self):
        model_packaging.write_checksums(self.path_model)
        payload, paths = self._entries()
        self.assertEqual(payload["algo"], "sha1")
        for expected in [
            "model.ubj",
            model_registry.MODEL_MANIFEST_FILE,
            "folds/FOLD00/model.ubj",
            "folds/FOLD01/model.ubj",
        ]:
            self.assertIn(expected, paths)
        # No meta.yaml ships, so it is not among the hashed files.
        self.assertNotIn("meta.yaml", paths)
        # A checksum file cannot hash itself, and the manifest *must* be covered.
        self.assertNotIn(model_registry.MODEL_CHECKSUM_FILE, paths)
        for entry in payload["files"]:
            self.assertEqual(set(entry), {"path", "hash", "bytes"})

    def test_recorded_digest_and_size_are_real(self):
        model_packaging.write_checksums(self.path_model)
        payload, _ = self._entries()
        entry = next(e for e in payload["files"] if e["path"] == "model.ubj")
        target = self.path_model.joinpath("model.ubj")
        self.assertEqual(entry["bytes"], target.stat().st_size)
        # The recorded digest is exactly what the shared iblutil hasher produces for the algo.
        self.assertEqual(entry["hash"], hashfile.sha1(target))

    def test_paths_are_relative_posix_and_sorted(self):
        model_packaging.write_checksums(self.path_model)
        _, paths = self._entries()
        self.assertEqual(paths, sorted(paths))
        for path in paths:
            self.assertFalse(path.startswith("/"))
            self.assertNotIn("\\", path)

    def test_write_is_deterministic(self):
        first = model_packaging.write_checksums(self.path_model).read_bytes()
        second = model_packaging.write_checksums(self.path_model).read_bytes()
        self.assertEqual(first, second)

    def test_the_model_card_is_left_out_of_the_digest_set(self):
        # Covering README.md would mean editing the card through the Hub breaks load_pretrained
        # for every user until checksums are regenerated.
        self.path_model.joinpath("README.md").write_text("# card\n")
        self.path_model.joinpath("LICENSE").write_text("CC-BY-4.0\n")
        model_packaging.write_checksums(self.path_model)
        _, paths = self._entries()
        self.assertNotIn("README.md", paths)
        self.assertNotIn("LICENSE", paths)
        # ... and editing the card afterwards must not break verification.
        self.path_model.joinpath("README.md").write_text("# card\n\nnow with a tag\n")
        self.assertTrue(model_registry.verify_checksums(self.path_model))

    def test_nested_ignored_files_are_not_hashed(self):
        # A .DS_Store inside a fold directory is routine on the macOS machines these are packaged
        # on; the bare-filename ignore fallback exists for exactly this.
        self.path_model.joinpath("folds", "FOLD00", ".DS_Store").write_bytes(b"junk")
        self.path_model.joinpath("folds", "FOLD01", "scratch.tmp").write_text("x")
        model_packaging.write_checksums(self.path_model)
        _, paths = self._entries()
        self.assertNotIn("folds/FOLD00/.DS_Store", paths)
        self.assertNotIn("folds/FOLD01/scratch.tmp", paths)

    def test_hub_added_files_present_at_write_time_are_not_hashed(self):
        # Re-hashing a downloaded snapshot must not record entries no download can satisfy.
        self.path_model.joinpath(".gitattributes").write_text("* text=auto\n")
        cache = self.path_model.joinpath(".cache", "huggingface")
        cache.mkdir(parents=True)
        cache.joinpath("download-metadata").write_text("{}")
        model_packaging.write_checksums(self.path_model)
        _, paths = self._entries()
        self.assertNotIn(".gitattributes", paths)
        self.assertEqual([p for p in paths if p.startswith(".cache/")], [])

    def test_files_excluded_from_upload_are_not_hashed(self):
        # Hashing a file the upload drops would make every downloaded model fail verification.
        for name in ("predictions.pqt", ".DS_Store", "scratch.tmp"):
            self.path_model.joinpath(name).write_text("x")
        model_packaging.write_checksums(self.path_model)
        _, paths = self._entries()
        for name in ("predictions.pqt", ".DS_Store", "scratch.tmp"):
            self.assertNotIn(name, paths)

    def test_the_trainers_run_directory_is_not_hashed(self):
        # The spatial trainer used to write its rolling early-stopping checkpoints to run/ inside
        # the model dir. They are optimizer state, useless to a caller, and were being both
        # hashed and uploaded -- 14.3 MB against a 4.6 MB model in ea-encoder-channel@2026_W32.
        run = self.path_model.joinpath("run")
        run.mkdir()
        run.joinpath("base_model_best.pt").write_bytes(b"optimizer state")
        run.joinpath("probe_confidence_best.pt").write_bytes(b"more state")
        model_packaging.write_checksums(self.path_model)
        _, paths = self._entries()
        self.assertEqual([p for p in paths if p.startswith("run/")], [])

    def test_the_golden_example_is_covered(self):
        # The example is load-bearing -- selftest compares against it -- so it must land inside
        # the digest set. (The model card is deliberately not covered; see above.)
        example = self.path_model.joinpath("example")
        example.mkdir()
        example.joinpath("features_sample.parquet").write_bytes(b"sample")
        example.joinpath("expected_predictions.parquet").write_bytes(b"golden")
        model_packaging.write_checksums(self.path_model)
        _, paths = self._entries()
        self.assertIn("example/features_sample.parquet", paths)
        self.assertIn("example/expected_predictions.parquet", paths)

    def test_written_checksums_round_trip_through_the_verifier(self):
        # The writer here and the load-path verifier in ibleatools must agree on the digest.
        model_packaging.write_checksums(self.path_model)
        self.assertTrue(model_registry.verify_checksums(self.path_model, missing_ok=False))


class TestValidateArtifacts(unittest.TestCase):
    """Every path the manifest's ``artifacts`` block names must actually be on disk."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_model_dir(self.tmp)
        self.index_file = self.path_model.joinpath(model_registry.MODEL_MANIFEST_FILE)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _rewrite(self, **artifacts):
        index = json.loads(self.index_file.read_text())
        index["artifacts"].update(artifacts)
        self.index_file.write_text(json.dumps(index))
        return index

    def test_a_freshly_packaged_model_validates(self):
        self.assertTrue(model_packaging.validate_artifacts(self.path_model))

    def test_fold_names_resolve_under_the_folds_directory(self):
        # `artifacts.folds` holds bare names like "FOLD00"; the real path is folds/FOLD00.
        self.assertFalse(self.path_model.joinpath("FOLD00").exists())
        self.assertTrue(self.path_model.joinpath("folds", "FOLD00").is_dir())
        self.assertTrue(model_packaging.validate_artifacts(self.path_model))

    def test_missing_weights_names_the_role_and_the_path(self):
        self.path_model.joinpath("model.ubj").unlink()
        with self.assertRaises(FileNotFoundError) as ctx:
            model_packaging.validate_artifacts(self.path_model)
        message = str(ctx.exception)
        self.assertIn("weights", message)
        self.assertIn("model.ubj", message)

    def test_missing_fold_names_the_role(self):
        shutil.rmtree(self.path_model.joinpath("folds", "FOLD01"))
        with self.assertRaises(FileNotFoundError) as ctx:
            model_packaging.validate_artifacts(self.path_model)
        message = str(ctx.exception)
        self.assertIn("folds", message)
        self.assertIn("FOLD01", message)

    def test_a_fold_missing_its_weights_does_not_pass(self):
        # Existence is not enough: the loader keeps a fold only if it holds its weights, so a
        # directory without model.ubj passes a bare existence check and is then silently dropped.
        self.path_model.joinpath("folds", "FOLD01", "model.ubj").unlink()
        with self.assertRaises(FileNotFoundError) as ctx:
            model_packaging.validate_artifacts(self.path_model)
        self.assertIn("FOLD01", str(ctx.exception))

    def test_a_fold_replaced_by_a_plain_file_does_not_pass(self):
        shutil.rmtree(self.path_model.joinpath("folds", "FOLD01"))
        self.path_model.joinpath("folds", "FOLD01").write_text("not a directory")
        with self.assertRaises(FileNotFoundError):
            model_packaging.validate_artifacts(self.path_model)

    def test_a_directory_artifact_is_accepted(self):
        # The spatial encoder publishes a context directory, not a single file.
        self._rewrite(context="atlas_pca/")
        self.path_model.joinpath("atlas_pca").mkdir()
        self.assertTrue(model_packaging.validate_artifacts(self.path_model))
        self.path_model.joinpath("atlas_pca").rmdir()
        with self.assertRaises(FileNotFoundError) as ctx:
            model_packaging.validate_artifacts(self.path_model)
        self.assertIn("context", str(ctx.exception))

    def test_an_unexpected_artifact_shape_raises_type_error(self):
        self._rewrite(weird={"nested": 1})
        with self.assertRaises(TypeError) as ctx:
            model_packaging.validate_artifacts(self.path_model)
        self.assertIn("weird", str(ctx.exception))

    def test_a_model_without_a_manifest_is_a_no_op(self):
        self.index_file.unlink()
        self.assertTrue(model_packaging.validate_artifacts(self.path_model))


class TestSplit(unittest.TestCase):
    """The published split turns "was this scored on held-out probes?" into a checkable fact."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.n_folds = 5
        self.pids = [str(uuid.uuid4()) for _ in range(10)]
        self.ifold = np.floor(np.arange(10) / 10 * self.n_folds)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _write(self, pids=None):
        model_packaging.write_split(
            self.tmp,
            pids if pids is not None else self.pids,
            self.ifold,
            random_seed=12345,
            n_folds=self.n_folds,
        )
        return json.loads(
            self.tmp.joinpath(model_packaging.MODEL_SPLIT_FILE).read_text()
        )

    def test_every_fold_is_reconstructed_and_partitions_the_pids(self):
        payload = self._write()
        self.assertEqual(len(payload["folds"]), self.n_folds)
        self.assertEqual(payload["random_seed"], 12345)
        test_sets = [set(f["test_pids"]) for f in payload["folds"]]
        union = set().union(*test_sets)
        self.assertEqual(union, set(self.pids))
        for i, left in enumerate(test_sets):
            for right in test_sets[i + 1 :]:
                self.assertEqual(left & right, set())
        for fold in payload["folds"]:
            self.assertEqual(
                set(fold["train_pids"]), set(self.pids) - set(fold["test_pids"])
            )

    def test_per_fold_hashes_match_hash_uuids_in_the_stored_order(self):
        from iblutil.numerical import hash_uuids

        payload = self._write()
        for fold in payload["folds"]:
            self.assertEqual(fold["hash_training"], hash_uuids(fold["train_pids"]))
            self.assertEqual(fold["hash_testing"], hash_uuids(fold["test_pids"]))

    def test_pid_order_is_preserved_not_sorted(self):
        # hash_uuids is order-sensitive, so sorting here would make the recorded hashes
        # unreproducible from split.json.
        payload = self._write()
        self.assertEqual(payload["pids"], list(self.pids))

    def test_split_sha256_is_stable_and_covers_the_payload(self):
        first = self._write()["split_sha256"]
        self.assertEqual(self._write()["split_sha256"], first)
        swapped = list(self.pids)
        swapped[0], swapped[1] = swapped[1], swapped[0]
        self.assertNotEqual(self._write(pids=swapped)["split_sha256"], first)

    def test_a_non_uuid_pid_raises_and_names_the_offender(self):
        with self.assertRaises(ValueError) as ctx:
            self._write(pids=["not-a-uuid"] + self.pids[1:])
        self.assertIn("not-a-uuid", str(ctx.exception))

    def test_accepts_a_numpy_object_array_of_pids(self):
        payload = self._write(pids=np.array(self.pids, dtype=object))
        self.assertEqual(payload["pids"], list(self.pids))

    def test_misaligned_pids_and_ifold_raise_rather_than_truncating(self):
        # The fold masks are built with zip(), which stops at the shorter sequence -- so a caller
        # whose ifold came from a filtered pid list would otherwise get a split.json listing every
        # pid while the folds account for only some, stamped with a valid digest.
        with self.assertRaises(ValueError) as ctx:
            model_packaging.write_split(self.tmp, self.pids, self.ifold[:4], n_folds=2)
        self.assertIn("aligned", str(ctx.exception))
        with self.assertRaises(ValueError):
            model_packaging.write_split(self.tmp, self.pids[:4], self.ifold, n_folds=5)

    def test_an_empty_split_raises(self):
        with self.assertRaises(ValueError):
            model_packaging.write_split(self.tmp, [], np.array([]), n_folds=2)

    def test_the_self_describing_labels_are_recorded(self):
        payload = self._write()
        self.assertEqual(payload["split_unit"], "probe_insertion_pid")
        self.assertIn("shuffle", payload["fold_assignment"])
        self.assertEqual(
            [fold["fold"] for fold in payload["folds"]], list(range(self.n_folds))
        )


class TestUpload(unittest.TestCase):
    """The upload sequence, with HfApi stubbed -- nothing here touches the network."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = self.tmp.joinpath("2026_W32_Cosmos_test")
        self.path_model.mkdir()

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _run(self, revision, tag_raises=False):
        calls = []

        class FakeApi:
            def __init__(self, token=None):
                calls.append(("HfApi", token))

            def create_repo(self, **kw):
                calls.append(
                    ("create_repo", kw["repo_id"], kw["private"], kw["exist_ok"])
                )

            def upload_folder(self, **kw):
                # uploading must target main (no revision=), so main is never left empty
                calls.append(
                    (
                        "upload_folder",
                        kw["repo_id"],
                        kw.get("revision"),
                        kw.get("ignore_patterns"),
                    )
                )
                return "commit"

            def create_tag(self, **kw):
                calls.append(("create_tag", kw["tag"]))
                if tag_raises:
                    raise RuntimeError("tag exists")

        import huggingface_hub

        original = huggingface_hub.HfApi
        huggingface_hub.HfApi = FakeApi
        try:
            model_packaging.upload_model(
                "org/repo", self.path_model, revision=revision, token="t"
            )
        finally:
            huggingface_hub.HfApi = original
        return calls

    def test_creates_repo_then_uploads_to_main_then_tags(self):
        calls = self._run("2026_W32")
        names = [c[0] for c in calls]
        # create_repo must come first: the original bug was tagging a repo that did not exist
        self.assertEqual(names, ["HfApi", "create_repo", "upload_folder", "create_tag"])
        # created private, so nothing goes world-readable as a side effect of a script
        self.assertEqual(calls[1][1:], ("org/repo", True, True))
        # revision must be None on upload_folder, i.e. the push lands on main
        self.assertIsNone(calls[2][2])
        self.assertEqual(calls[3][1], "2026_W32")

    def test_predictions_are_never_uploaded(self):
        ignore = self._run("2026_W32")[2][3]
        self.assertIn("predictions.pqt", ignore)

    def test_the_trainers_run_directory_is_never_uploaded(self):
        # The spatial trainer's early-stopping checkpoints. Kept locally as a training artefact,
        # never published: they are optimizer state a caller has no use for.
        self.assertIn("run/*", self._run("2026_W32")[2][3])

    def test_no_revision_skips_tagging(self):
        self.assertEqual([c[0] for c in self._run(None)][-1], "upload_folder")

    def test_existing_tag_warns_rather_than_moving_it(self):
        # Tags are immutable citations; a failure to create one must not abort the publish.
        calls = self._run("2026_W32", tag_raises=True)
        self.assertIn("create_tag", [c[0] for c in calls])


if __name__ == "__main__":
    unittest.main()


def _make_seed_ensemble_dir(path_models: Path, n_seeds: int = 2) -> Path:
    """Build a channel-transformer-shaped release: weights and scaler once per seed.

    ``validate_artifacts`` only ever asks whether a path exists, so the weights here are
    placeholder bytes rather than real checkpoints -- keeping the fixture fast and focused on
    the layout, which is the thing under test. The manifest mirrors what
    ``sources/training/train_probe_transformer.py`` writes: ``weights`` and ``scaler`` are
    per-seed *basenames*, and ``seeds`` lists the directories they live in.
    """
    path_model = path_models.joinpath("ea-decoder-channel-transformer")
    seeds = [f"SEED{i:02d}" for i in range(n_seeds)]
    for seed in seeds:
        seed_dir = path_model.joinpath(seed)
        seed_dir.mkdir(parents=True)
        seed_dir.joinpath("best_model.pt").write_bytes(b"not a real checkpoint")
        seed_dir.joinpath("feature_scaler.npz").write_bytes(b"not a real scaler")
    index = {
        "task": "region-classification-transformer",
        "model_class": "ProbeTransformer",
        "artifacts": {
            "weights": "best_model.pt",
            "scaler": "feature_scaler.npz",
            "seeds": seeds,
        },
    }
    path_model.joinpath(model_registry.MODEL_MANIFEST_FILE).write_text(json.dumps(index))
    return path_model


class TestValidateArtifactsSeedEnsemble(unittest.TestCase):
    """A seed ensemble stores weights per seed, so its manifest entries are per-seed basenames.

    ``ProbeTransformerClassifier._load_seed`` joins ``artifacts.weights`` onto each
    ``artifacts.seeds`` directory; validation has to resolve them the same way or it rejects a
    release the loader reads perfectly well.
    """

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.path_model = _make_seed_ensemble_dir(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_per_seed_weights_and_scaler_resolve_under_each_seed(self):
        # The failure this reproduces: weights resolved against the model root, where a seed
        # ensemble deliberately keeps no copy.
        self.assertFalse(self.path_model.joinpath("best_model.pt").exists())
        self.assertTrue(self.path_model.joinpath("SEED00", "best_model.pt").is_file())
        self.assertTrue(model_packaging.validate_artifacts(self.path_model))

    def test_a_seed_missing_its_weights_does_not_pass(self):
        self.path_model.joinpath("SEED01", "best_model.pt").unlink()
        with self.assertRaises(FileNotFoundError) as ctx:
            model_packaging.validate_artifacts(self.path_model)
        self.assertIn("SEED01", str(ctx.exception))

    def test_a_seed_missing_its_scaler_does_not_pass(self):
        self.path_model.joinpath("SEED00", "feature_scaler.npz").unlink()
        with self.assertRaises(FileNotFoundError) as ctx:
            model_packaging.validate_artifacts(self.path_model)
        self.assertIn("SEED00", str(ctx.exception))

    def test_a_seed_replaced_by_a_plain_file_does_not_pass(self):
        shutil.rmtree(self.path_model.joinpath("SEED01"))
        self.path_model.joinpath("SEED01").write_text("not a directory")
        with self.assertRaises(FileNotFoundError):
            model_packaging.validate_artifacts(self.path_model)


class TestUploadModel(unittest.TestCase):
    """upload_model's Hub calls, against a mocked HfApi (no network, no token)."""

    def _upload(self, **kwargs):
        from unittest import mock

        with mock.patch("huggingface_hub.HfApi") as api_class:
            model_packaging.upload_model(
                "org/repo", Path(tempfile.mkdtemp()), revision="2026_W39", **kwargs
            )
        return api_class.return_value

    def test_replace_mirrors_the_release_on_main(self):
        # A new release must not inherit files the previous one shipped and it does not.
        api = self._upload(replace=True)
        self.assertEqual(api.upload_folder.call_args.kwargs["delete_patterns"], "*")
        api.create_tag.assert_called_once()

    def test_default_upload_deletes_nothing(self):
        api = self._upload()
        self.assertIsNone(api.upload_folder.call_args.kwargs["delete_patterns"])

