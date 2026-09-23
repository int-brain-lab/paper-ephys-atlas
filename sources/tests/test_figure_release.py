"""Tests for the figure loader shim's split-agreement guard.

Pure dict logic over split payloads -- no models, no torch -- so it runs anywhere. Guards
cross-model figures against silently combining models that held out different insertions.
"""

import logging
import sys
import unittest
from pathlib import Path

# scripts/figures/ is not a package; the figure scripts import their helpers as siblings by directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2].joinpath("scripts", "figures")))

from _release import check_split_agreement  # noqa: E402


def _holdout(test_pids, sha=None):
    return {"test_pids": list(test_pids), "split_sha256": sha}


def _kfold(pids, sha):
    return {"pids": list(pids), "folds": [{"fold": 0, "test_pids": list(pids)}], "split_sha256": sha}


class TestSplitAgreement(unittest.TestCase):
    def test_identical_digests_pass(self):
        a = _holdout(["p1", "p2"], sha="deadbeef")
        b = _holdout(["p1", "p2"], sha="deadbeef")
        self.assertTrue(check_split_agreement([a, b]))

    def test_same_test_pids_without_matching_digest_pass(self):
        # Same held-out insertions, digests absent -> compared on the test-pid set.
        a = _holdout(["p2", "p1"])
        b = _holdout(["p1", "p2"])
        self.assertTrue(check_split_agreement([a, b]))

    def test_different_test_pids_raise(self):
        a = _holdout(["p1", "p2"])
        b = _holdout(["p1", "p3"])
        with self.assertRaises(ValueError) as ctx:
            check_split_agreement([a, b], names=["clf", "enc"])
        self.assertIn("DIFFERENT held-out insertions", str(ctx.exception))

    def test_different_test_pids_warn_returns_false(self):
        a = _holdout(["p1", "p2"])
        b = _holdout(["p1", "p3"])
        with self.assertLogs(level=logging.WARNING):
            self.assertFalse(check_split_agreement([a, b], on_mismatch="warn"))

    def test_a_missing_split_cannot_be_verified_and_warns(self):
        a = _holdout(["p1", "p2"], sha="x")
        with self.assertLogs(level=logging.WARNING):
            self.assertTrue(check_split_agreement([a, None]))

    def test_single_model_is_a_noop(self):
        self.assertTrue(check_split_agreement([_holdout(["p1"])]))

    def test_kfold_with_differing_digests_cannot_be_verified(self):
        # No single held-out set to compare and digests differ -> warn, do not falsely fail.
        a = _kfold(["p1", "p2"], sha="aaa")
        b = _kfold(["p1", "p2"], sha="bbb")
        with self.assertLogs(level=logging.WARNING):
            self.assertTrue(check_split_agreement([a, b]))


class TestSpatialSplitIsComparable(unittest.TestCase):
    """A published spatial split must reach this guard as data it can actually compare.

    The guard is only useful if every family's ``split.json`` exposes a held-out set it can see.
    The spatial writer used to emit the training loader's ``p_te_names``, which
    ``_held_out_pids`` does not recognise -- so a channel-vs-unit comparison fell into the
    "cannot be verified" branch and passed with a warning, which is precisely how a real
    mismatch would have gone unnoticed. ``ephys_atlas.release._normalised_split`` is what closes
    that, so it is checked here against the guard rather than only at the writer.

    Imported from ``ephys_atlas.release``, whose module scope is torch-free (``write_spatial_release``
    imports torch lazily), so this file stays runnable in the same process as the xgboost tests.
    """

    def setUp(self):
        from ephys_atlas.release import _normalised_split

        self.normalise = _normalised_split
        # The same three insertions, as the two trainers would each record them.
        self.spatial = self.normalise(
            dict(p_tr_names=["a"], p_va_names=["b"], p_te_names=["c"])
        )
        self.unit = {
            "train_pids": ["a"],
            "validation_pids": ["b"],
            "test_pids": ["c"],
        }

    def test_matching_spatial_and_unit_splits_are_confirmed_not_merely_unverifiable(self):
        with self.assertNoLogs(level=logging.WARNING):
            self.assertTrue(
                check_split_agreement([self.spatial, self.unit], names=["channel", "unit"])
            )

    def test_a_real_disagreement_is_now_detected(self):
        divergent = {"train_pids": ["a", "c"], "validation_pids": ["b"], "test_pids": ["z"]}
        with self.assertRaises(ValueError) as ctx:
            check_split_agreement(
                [self.spatial, divergent], names=["channel", "unit"]
            )
        self.assertIn("DIFFERENT held-out insertions", str(ctx.exception))

    def test_the_digest_is_stable_across_key_order_and_pid_order(self):
        # check_split_agreement's fast path is digest equality, so the digest must not depend on
        # which shape the caller happened to hand over.
        already_normalised = self.normalise(
            {"validation_pids": ["b"], "test_pids": ["c"], "train_pids": ["a"]}
        )
        self.assertEqual(already_normalised["split_sha256"], self.spatial["split_sha256"])


if __name__ == "__main__":
    unittest.main()
