import unittest

import cv2
import numpy as np

from benchmarks.cambridge_match_video.create_video import relative_pose_error
from benchmarks.bcom_match_video.create_video import undistort
from benchmarks.chess_match_video.create_video import epipolar_status, fit_panel


class GeometryTest(unittest.TestCase):
    def test_pose_with_different_cameras_and_distortion(self):
        rng = np.random.default_rng(42)
        xyz = np.column_stack((rng.uniform(-1, 1, 200), rng.uniform(-.7, .7, 200), rng.uniform(3, 8, 200)))
        rotation_vector = np.array([.04, -.07, .02])
        rotation, _ = cv2.Rodrigues(rotation_vector)
        translation = np.array([.3, .04, .05])
        K0 = np.array([[1300., 0, 960], [0, 1300., 540], [0, 0, 1]])
        K1 = np.array([[1500., 0, 960], [0, 1500., 540], [0, 0, 1]])
        d0 = np.array([.08, 0, 0, 0, 0])
        d1 = np.array([-.05, 0, 0, 0, 0])
        p0, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), K0, d0)
        p1, _ = cv2.projectPoints(xyz, rotation_vector, translation, K1, d1)
        relative = np.eye(4)
        relative[:3, :3] = rotation
        relative[:3, 3] = translation
        result = relative_pose_error(p0.reshape(-1, 2), p1.reshape(-1, 2), np.eye(4), np.linalg.inv(relative),
                                     {"K": K0, "distortion": d0}, {"K": K1, "distortion": d1}, 0, .5)
        self.assertEqual(result["status"], "ok")
        self.assertLess(result["pose_error_deg"], .1)

    def test_landscape_image_keeps_aspect_ratio(self):
        panel, scale, offset = fit_panel(np.zeros((1080, 1920, 3), dtype=np.uint8), 480, 360)
        self.assertEqual(panel.shape, (360, 480, 3))
        np.testing.assert_allclose(scale, [.25, .25])
        np.testing.assert_array_equal(offset, [0, 45])

    def test_epipolar_status_uses_both_camera_calibrations(self):
        K0 = np.array([[1300., 0, 960], [0, 1300., 540], [0, 0, 1]])
        K1 = np.array([[1500., 0, 960], [0, 1500., 540], [0, 0, 1]])
        d0 = np.array([.08, 0, 0, 0, 0])
        d1 = np.array([-.05, 0, 0, 0, 0])
        xyz = np.array([[.3, .4, 3.], [-.3, .2, 4.]])
        p0, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), K0, d0)
        p1, _ = cv2.projectPoints(xyz, np.zeros(3), np.array([.5, 0., 0.]), K1, d1)
        corrected0 = undistort(p0.reshape(-1, 2), K0, d0)
        corrected1 = undistort(p1.reshape(-1, 2), K1, d1)
        corrected1[1, 1] += 200
        relative = np.eye(4)
        relative[0, 3] = .5
        np.testing.assert_array_equal(epipolar_status(corrected0, corrected1, np.eye(4), np.linalg.inv(relative), K0, 1e-4, K1=K1), [1, 0])


if __name__ == "__main__":
    unittest.main()
