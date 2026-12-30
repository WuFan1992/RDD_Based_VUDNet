import unittest

import cv2
import numpy as np

from benchmarks.bcom_match_video.create_video import epipolar_status, qvec_to_rotation, undistort
from benchmarks.chess_match_video.create_video import select_colored_matches


class GeometryTest(unittest.TestCase):
    def test_colmap_quaternion_convention(self):
        q = np.array([np.sqrt(.5), 0, 0, np.sqrt(.5)])
        expected = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
        np.testing.assert_allclose(qvec_to_rotation(q), expected, atol=1e-12)

    def test_simple_radial_undistortion(self):
        K = np.array([[478., 0, 320], [0, 478., 240], [0, 0, 1]])
        distortion = np.array([.014, 0, 0, 0, 0])
        points3d = np.array([[.3, -.4, 2], [-.5, .2, 3], [.2, .5, 1.5]])
        distorted, _ = cv2.projectPoints(points3d, np.zeros(3), np.zeros(3), K, distortion)
        expected, _ = cv2.projectPoints(points3d, np.zeros(3), np.zeros(3), K, None)
        np.testing.assert_allclose(undistort(distorted.reshape(-1, 2), K, distortion), expected.reshape(-1, 2), atol=1e-5)

    def test_epipolar_classification_and_zero_baseline(self):
        K = np.eye(3)
        pose0 = np.eye(4)
        pose1 = np.eye(4)
        pose1[0, 3] = 1
        points0 = np.array([[.1, .2], [.1, .2]])
        points1 = np.array([[.3, .2], [.3, .5]])
        np.testing.assert_array_equal(epipolar_status(points0, points1, pose0, pose1, K, 1e-4), [1, 0])
        np.testing.assert_array_equal(epipolar_status(points0, points1, pose0, pose0, K, 1e-4), [-1, -1])

    def test_colored_selection_includes_inconsistent_matches(self):
        status = np.array([1] * 100 + [0, -1], dtype=np.int8)
        selected = select_colored_matches(status, 20)
        self.assertEqual(len(selected), 20)
        self.assertEqual(len(np.unique(selected)), 20)
        self.assertIn(0, status[selected])


if __name__ == "__main__":
    unittest.main()
