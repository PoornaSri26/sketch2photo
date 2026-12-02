"""Correctness tests for the sketch-to-photo pipeline: retrieval maths, calibration, folds.

No training and no corpus.
    py -3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from src.data import make_folds  # noqa: E402
from src.metrics import (  # noqa: E402
    apply_platt,
    cmc,
    expected_calibration_error,
    fit_platt,
    mean_average_precision,
    roc_auc,
    score_matrix,
    shortlist,
    tar_at_far,
)


class TestRetrievalMetrics(unittest.TestCase):
    def test_score_matrix_is_cosine(self):
        q = np.array([[1.0, 0.0], [0.0, 2.0]])
        g = np.array([[1.0, 0.0], [1.0, 1.0]])
        s = score_matrix(q, g)
        self.assertAlmostEqual(float(s[0, 0]), 1.0, places=6)
        self.assertAlmostEqual(float(s[0, 1]), 1.0 / np.sqrt(2.0), places=6)
        self.assertAlmostEqual(float(s[1, 0]), 0.0, places=6)

    def test_cmc_rank1_and_rank2(self):
        gallery = ["a", "b", "c"]
        scores = np.array([[0.9, 0.1, 0.0], [0.5, 0.4, 0.0]])
        out = cmc(scores, ["a", "b"], gallery, ranks=(1, 2))
        self.assertAlmostEqual(out["rank1"], 0.5)   # only query "a" is first
        self.assertAlmostEqual(out["rank2"], 1.0)   # "b" is second

    def test_mean_average_precision(self):
        self.assertAlmostEqual(mean_average_precision(np.array([[0.9, 0.1]]), ["a"], ["a", "b"]), 1.0)
        self.assertAlmostEqual(mean_average_precision(np.array([[0.1, 0.9]]), ["a"], ["a", "b"]), 0.5)

    def test_verification_metrics(self):
        genuine = np.array([0.9, 0.8, 0.95])
        impostor = np.array([0.1, 0.2, 0.05])
        self.assertAlmostEqual(roc_auc(genuine, impostor), 1.0)
        self.assertAlmostEqual(tar_at_far(genuine, impostor, far=0.5), 1.0)
        self.assertAlmostEqual(tar_at_far(genuine, impostor, far=0.0), 1.0)


class TestCalibration(unittest.TestCase):
    def test_platt_is_monotone_and_bounded(self):
        rng = np.random.default_rng(0)
        genuine = rng.normal(0.8, 0.08, 200)
        impostor = rng.normal(0.2, 0.08, 200)
        calib = fit_platt(genuine, impostor)
        self.assertGreater(calib["a"], 0.0)
        probs = apply_platt(np.array([0.1, 0.4, 0.9]), calib)
        self.assertTrue(np.all(probs > 0.0) and np.all(probs < 1.0))
        self.assertTrue(np.all(np.diff(probs) > 0))

    def test_ece_of_a_perfectly_calibrated_constant(self):
        rep = expected_calibration_error(np.full(8, 0.5), np.array([1, 0] * 4))
        self.assertAlmostEqual(rep["ece"], 0.0, places=9)

    def test_shortlist_ranks_and_abstains(self):
        scores = np.array([0.2, 0.9, 0.5])
        gallery = ["a", "b", "c"]
        rows = shortlist(scores, gallery, k=3, probs=np.array([0.05, 0.6, 0.2]))
        self.assertEqual([r["rank"] for r in rows], [1, 2, 3])
        self.assertEqual([r["candidate"] for r in rows], ["b", "c", "a"])
        self.assertFalse(any(r["inconclusive"] for r in rows))
        weak = shortlist(scores, gallery, k=3, probs=np.full(3, 0.2))
        self.assertTrue(all(r["inconclusive"] for r in weak))


class TestFolds(unittest.TestCase):
    def test_every_identity_is_tested_once_per_repeat_and_splits_are_disjoint(self):
        ids = [f"id{i:02d}" for i in range(15)]
        manifest = {
            "identities": [{"identity_id": i, "role": "identity"} for i in ids]
            + [{"identity_id": f"d{i}", "role": "distractor"} for i in range(3)]
        }
        cfg = {"folds": 3, "repeats": 2, "seed": 0}
        with tempfile.TemporaryDirectory() as td:
            folds = make_folds(manifest, cfg, td)
            self.assertEqual(len(folds), 6)
            for rep in range(2):
                tested: list[str] = []
                for f in [x for x in folds if x["repeat"] == rep]:
                    self.assertFalse(set(f["train"]) & set(f["test"]))
                    self.assertFalse(set(f["train"]) & set(f["val"]))
                    self.assertFalse(set(f["val"]) & set(f["test"]))
                    self.assertTrue(f["val"])
                    tested.extend(f["test"])
                self.assertEqual(sorted(tested), sorted(ids))  # exactly once each
                self.assertEqual(len(tested), len(set(tested)))
            self.assertTrue((Path(td) / "folds.json").exists())


if __name__ == "__main__":
    unittest.main()
