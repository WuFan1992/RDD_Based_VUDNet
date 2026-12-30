"""Check MegaDepth-View index interpretation and pose direction."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from benchmarks.descriptor_match_visualization_megadepthview.visualize import load_pair
from benchmarks.descriptor_match_visualization_megadepthview.rank_pairs import FeatureCache, summarize
from benchmarks.utils import compute_symmetrical_epipolar_errors


class MegaDepthViewGeometryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "images").mkdir()
        self.index = self.root / "hard_indices.npz"
        self.K0 = np.array([[400., 0., 160.], [0., 400., 120.], [0., 0., 1.]])
        self.K1 = np.array([[500., 0., 150.], [0., 500., 110.], [0., 0., 1.]])
        pose0 = np.eye(4)
        pose1 = np.eye(4)
        pose1[0, 3] = 0.4
        pair = {"pair_names": ("first.jpg", "second.jpg"), "intrisinic": (self.K0, self.K1),
                "pose": (pose0, pose1)}
        np.savez(self.index, indices=np.array([pair], dtype=object))

    def tearDown(self):
        self.tmp.cleanup()

    def test_reverse_swaps_intrinsics_poses_and_epipolar_direction(self):
        pair, key, reversed_pair = load_pair(self.root, self.index, pair_index=0)
        reverse, _, reversed_flag = load_pair(self.root, self.index, image0="second.jpg", image1="first.jpg")
        self.assertEqual(key, "intrisinic")
        self.assertFalse(reversed_pair)
        self.assertTrue(reversed_flag)
        np.testing.assert_array_equal(reverse.K0, self.K1)
        np.testing.assert_array_equal(reverse.K1, self.K0)
        np.testing.assert_allclose(reverse.t_gt, -pair.t_gt)
        # A 3D point seen by both cameras under the world-to-camera poses.
        point0 = np.array([[160., 120.]])
        point1 = np.array([[190., 110.]])  # X/Z=0.4/5 in camera 1
        error = compute_symmetrical_epipolar_errors(pair.T0_to_1, point0, point1, pair.K0, pair.K1, device="cpu")
        reversed_error = compute_symmetrical_epipolar_errors(reverse.T0_to_1, point1, point0, reverse.K0, reverse.K1, device="cpu")
        self.assertLess(float(error[0]), 1e-12)
        self.assertLess(float(reversed_error[0]), 1e-12)

    def test_unindexed_pair_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "not present"):
            load_pair(self.root, self.index, image0="first.jpg", image1="missing.jpg")

    def test_duplicate_pair_requires_and_accepts_explicit_index(self):
        with np.load(self.index, allow_pickle=True) as saved:
            pair = saved["indices"][0]
        np.savez(self.index, indices=np.array([pair, pair], dtype=object))
        with self.assertRaisesRegex(ValueError, r"\[0, 1\]"):
            load_pair(self.root, self.index, image0="second.jpg", image1="first.jpg")
        chosen, _, reversed_flag = load_pair(self.root, self.index, pair_index=1,
                                             image0="second.jpg", image1="first.jpg")
        self.assertEqual(chosen.pair_index, 1)
        self.assertTrue(reversed_flag)

    def test_intrinsic_spelling_is_also_supported(self):
        with np.load(self.index, allow_pickle=True) as saved:
            pair = saved["indices"][0]
        pair["intrinsic"] = pair.pop("intrisinic")
        np.savez(self.index, indices=np.array([pair], dtype=object))
        _, key, _ = load_pair(self.root, self.index, pair_index=0)
        self.assertEqual(key, "intrinsic")


class RankingTest(unittest.TestCase):
    def test_pareto_frontier_excludes_dominated_ties(self):
        values = [(100, 10), (100, 15), (90, 11), (90, 11), (80, 5), (80, 5)]
        rows = {i: {"pair_index": i, "image0": f"{i}a", "image1": f"{i}b", "status": "ok",
                    "correct": correct, "incorrect": bad, "total": correct + bad,
                    "precision": correct / (correct + bad)}
                for i, (correct, bad) in enumerate(values)}
        result = summarize(rows, len(rows), {})
        self.assertEqual([row["pair_index"] for row in result["pareto_frontier"]], [0, 4, 5])

    def test_cache_preserves_features_and_reuses_same_image(self):
        calls = []
        def extractor(image):
            calls.append(1)
            return {"keypoints": image.clone(), "descriptors": image.clone() * 2}
        cache = FeatureCache(extractor, torch.device("cpu"), 1024)
        cache.set_pair("same", "same")
        expected = cache(torch.tensor([[1., 2.]]))
        actual = cache(torch.tensor([[1., 2.]]))
        torch.testing.assert_close(expected["keypoints"], actual["keypoints"])
        torch.testing.assert_close(expected["descriptors"], actual["descriptors"])
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
