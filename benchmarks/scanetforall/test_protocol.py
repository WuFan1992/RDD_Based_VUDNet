"""Checks for ScanNet's pixel-space preprocessing and shared evaluation."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch

from benchmarks.mega1500forall.test_protocol import DummyPosA
from benchmarks.scanetforall.run import ScanNetMatcher, evaluate, parse_args
from src.PosA_helper import PosAHelper


class ScanNetProtocolTest(unittest.TestCase):
    def test_native_helper_matches_on_pre_resized_images(self):
        rng = np.random.default_rng(42)
        image0 = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
        image1 = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
        reference, adapter = DummyPosA(), DummyPosA()
        expected = PosAHelper(reference).match(image0, image1, thr=0.01, resize=None, top_k=3)
        helper = ScanNetMatcher("ours", lambda x: adapter.extract(x)[0], torch.device("cpu"),
                                None, "dual-softmax", 0.01, 20.0, 0.0)
        actual = helper.match(image0, image1)
        for left, right in zip(expected, actual):
            np.testing.assert_array_equal(left, right)
        for left, right in zip(reference.inputs, adapter.inputs):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_synthetic_dataset_exports_pair_diagnostics(self):
        with tempfile.TemporaryDirectory(prefix="scanetforall_") as folder:
            root = Path(folder)
            scene = root / "scene0000_00"
            for name in ("color", "pose", "intrinsic"):
                (scene / name).mkdir(parents=True)
            for i in range(2):
                self.assertTrue(cv2.imwrite(str(scene / "color" / f"{i}.jpg"), np.full((64, 96, 3), 127, np.uint8)))
                pose = np.eye(4)
                pose[0, 3] = i
                np.savetxt(scene / "pose" / f"{i}.txt", pose)
            np.savetxt(scene / "intrinsic" / "intrinsic_color.txt", np.array([[80, 0, 48], [0, 80, 32], [0, 0, 1]]))
            np.savez(root / "test.npz", name=np.array([[0, 0, 0, 1]]))
            weights = root / "dummy.pth"
            weights.write_bytes(b"not a trained checkpoint")
            args = parse_args(["--model", "disk", "--data-root", str(root), "--weights", str(weights),
                               "--output-dir", str(root / "out"), "--device", "cpu", "--pose-estimator", "opencv",
                               "--resize", "96", "64", "--ransac-thresholds", "1.0"])
            points = torch.tensor([[10., 10.], [20., 12.], [30., 18.], [40., 20.], [50., 30.], [60., 35.]])
            extract = lambda image: {"keypoints": points, "descriptors": torch.eye(len(points))}
            estimate = (np.eye(3), np.array([[-1.], [0.], [0.]]), np.ones(len(points), dtype=bool))
            with patch("benchmarks.scanetforall.run.build_extractor", return_value=extract), \
                 patch("benchmarks.scanetforall.run._estimate_relative_pose", return_value=estimate):
                summary = evaluate(args)
            manifest = json.loads((root / "out/manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["num_pairs"], 1)
            self.assertEqual(manifest["matcher_policy"], "dual-softmax")
            self.assertEqual(summary["best_ransac_pixel_threshold"], 1.0)
            self.assertTrue((root / "out/ransac_1px/pairs.csv").is_file())
            self.assertEqual(summary["best"]["mean_matches"], 6)


if __name__ == "__main__":
    unittest.main()
