import unittest

import cv2
import numpy as np

from benchmarks.bcom_match_video.create_video import qvec_to_rotation, undistort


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


if __name__ == "__main__":
    unittest.main()
