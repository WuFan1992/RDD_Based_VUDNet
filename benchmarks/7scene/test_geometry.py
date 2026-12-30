import unittest
import numpy as np
import cv2

from .data import associate, rotation_error, similarity


class GeometryTest(unittest.TestCase):
    def test_alignment_and_pnp(self):
        rng = np.random.default_rng(42)
        centers = rng.normal(size=(30, 3))
        rotation = cv2.Rodrigues(np.array([0.2, -0.1, 0.3]))[0]
        scale, translation = 1.7, np.array([3., 1., -2.])
        target = scale * centers @ rotation.T + translation
        s, r, t = similarity(centers, target)
        np.testing.assert_allclose(s, scale, atol=1e-10)
        np.testing.assert_allclose(r, rotation, atol=1e-10)
        np.testing.assert_allclose(t, translation, atol=1e-10)
        self.assertAlmostEqual(rotation_error(r, rotation), 0, places=5)
        points = rng.uniform(-1, 1, (100, 3)); points[:, 2] += 5
        K = np.array([[525., 0, 320], [0, 525, 240], [0, 0, 1]])
        rv = np.array([0.03, -0.1, 0.05]); tv = np.array([0.1, -0.2, 0.3])
        xy = cv2.projectPoints(points, rv, tv, K, None)[0].reshape(-1, 2)
        ok, actual_r, actual_t, inliers = cv2.solvePnPRansac(points, xy, K, None, flags=cv2.SOLVEPNP_EPNP)
        self.assertTrue(ok)
        self.assertEqual(len(inliers), len(points))
        np.testing.assert_allclose(actual_t.flatten(), tv, atol=1e-5)
        self.assertLess(rotation_error(cv2.Rodrigues(actual_r)[0], cv2.Rodrigues(rv)[0]), 1e-4)

    def test_nearest_map_association_and_duplicate_rejection(self):
        query = np.array([[1., 1.], [2., 2.], [3., 3.], [4., 4.]])
        reference = np.array([[10.1, 10.], [10.5, 10.], [20.1, 20.], [90., 90.]])
        obs = np.array([[10., 10.], [20., 20.]])
        ids = np.array([7, 8])
        xyz = {7: np.array([1., 2., 3.]), 8: np.array([4., 5., 6.])}
        q, points = associate(query, reference, np.ones(4), obs, ids, xyz, 2)
        np.testing.assert_allclose(q, query[[0, 2]])
        np.testing.assert_allclose(points, [xyz[7], xyz[8]])

    def test_failures_count_in_recall(self):
        from .run import summary
        rows = [
            {'status': 'ok', 'translation_error_m': 0.01, 'rotation_error_deg': 1.0},
            {'status': 'pnp_failed'},
            {'status': 'invalid_ground_truth'},
        ]
        result = summary(rows)
        self.assertEqual(result['valid_ground_truth'], 2)
        self.assertEqual(result['failure_rate_percent'], 50)
        self.assertEqual(result['recall_5cm_5deg_percent'], 50)


if __name__ == '__main__':
    unittest.main()
