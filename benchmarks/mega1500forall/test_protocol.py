"""Check that our RDD preprocessing and matching reproduce RDD_helper."""
import unittest

import numpy as np
import torch
import torch.nn as nn

from benchmarks.mega1500forall.extractors import PairMatcher
from src.RDD_helper import RDD_helper


class DummyRDD(nn.Module):
    def __init__(self):
        super().__init__()
        self.top_k = 3
        self.device = torch.device("cpu")
        self.inputs = []

    def set_softdetect(self, top_k):
        self.top_k = top_k

    def extract(self, image):
        self.inputs.append(image.clone())
        return [{"keypoints": torch.tensor([[10., 10.], [40., 25.], [70., 30.]]),
                 "descriptors": torch.eye(3)}]


class ProtocolTest(unittest.TestCase):
    def test_rdd_helper_parity(self):
        generator = np.random.default_rng(42)
        image0 = generator.integers(0, 256, (97, 135, 3), dtype=np.uint8)
        image1 = generator.integers(0, 256, (121, 93, 3), dtype=np.uint8)
        reference = DummyRDD()
        adapter = DummyRDD()
        expected = RDD_helper(reference).match(image0, image1, thr=0.01, resize=320, top_k=3)
        matcher = PairMatcher("ours", lambda x: adapter.extract(x)[0], torch.device("cpu"),
                              resize=320, matcher="dual-softmax", threshold=0.01,
                              inv_temperature=20.0, mnn_threshold=0.0)
        actual = matcher.match(image0, image1)
        for expected_array, actual_array in zip(expected, actual):
            np.testing.assert_allclose(actual_array, expected_array, rtol=1e-6, atol=1e-6)
        for expected_tensor, actual_tensor in zip(reference.inputs, adapter.inputs):
            torch.testing.assert_close(actual_tensor, expected_tensor, rtol=0, atol=0)

    def test_mnn_ties_do_not_generate_many_to_many_matches(self):
        def duplicate_features(image):
            return {"keypoints": torch.tensor([[10., 10.], [20., 20.]]),
                    "descriptors": torch.tensor([[1., 0.], [1., 0.]])}
        matcher = PairMatcher("xfeat", duplicate_features, torch.device("cpu"),
                              resize=64, matcher="mnn", threshold=0.01,
                              inv_temperature=20.0, mnn_threshold=0.0)
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        points0, points1, scores = matcher.match(image, image)
        np.testing.assert_array_equal(points0, [[10., 10.]])
        np.testing.assert_array_equal(points1, [[10., 10.]])
        np.testing.assert_allclose(scores, [1.])


if __name__ == "__main__":
    unittest.main()
