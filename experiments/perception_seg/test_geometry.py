"""Small offline regression tests. Run using Isaac python.bat."""

from pathlib import Path
import sys
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from cap.robot.carton_seg import H, W, features, fit_table, robot_self_filter, unproject
from cap.robot.flap_vision import TABLE_Z, cardboard_points, localize, VisualCarton


class TestGeometry(unittest.TestCase):
    def test_unprojection(self):
        z = np.linspace(0.1, 1.8, 9600).reshape(80, 120)
        z[5, :5] = [np.inf, np.nan, 0.07, 2.0, 0.0]
        rgb = np.broadcast_to(np.array([185, 142, 88]), (*z.shape, 3))
        intr = (87.0, 90.0, 60.0, 40.0)
        dist = (0.012, -0.01, 0.003, -0.004, 0.0005)
        tf = np.eye(4)
        tf[:3, :3] = Rotation.from_euler("xyz", [0.4, 0.5, 0.1]).as_matrix()
        tf[:3, 3] = [0.4, 0.2, 0.9]
        xyz, depth = unproject(z, intr, dist, tf, 0.07)
        self.assertEqual((depth == 0).sum(), 5)
        expected = cardboard_points(rgb, z, intr, dist, 0.07) @ tf[:3, :3].T + tf[:3, 3]
        np.testing.assert_allclose(xyz[depth > 0], expected, atol=5e-7)

    def test_tilt_noise_and_outliers(self):
        rng = np.random.default_rng(26)
        y, x = np.mgrid[0:0.8:160j, 0:1.2:256j]
        z = 0.663 + 0.03 * x - 0.04 * y + rng.normal(0, 0.001, x.shape)
        z[20:100, 100:240] = rng.uniform(0.45, 0.9, (80, 140))
        pts = np.stack((x, y, z), -1)
        p = fit_table(pts)
        self.assertLess(abs(p.table_z - 0.663), 0.001)
        self.assertLess(abs(p.height(np.array([0.6, 0.2, 0.673]))), 0.001)
        self.assertEqual(p.table_z, fit_table(pts).table_z)
        self.assertGreater(p.support, 20000)
        empty = fit_table(np.zeros_like(pts))
        self.assertEqual((empty.table_z, empty.support), (TABLE_Z, 0))

    def test_floor_inside_carton(self):
        rng = np.random.default_rng(7)
        x = rng.uniform(0, 1.2, 10000)
        y = rng.uniform(0.0, 0.7, 10000)
        x[:6000] = rng.uniform(0.4, 0.8, 6000)
        y[:6000] = rng.uniform(0.1, 0.4, 6000)
        z = np.full_like(x, 0.68)
        z[:6000] += 0.006
        p = fit_table(np.stack((x, y, z), -1))
        self.assertLess(abs(p.table_z - 0.68), 1e-5)
        self.assertGreater(p.support, 3500)

    def test_features(self):
        v, u = np.mgrid[:H, :W]
        xyz = np.stack((u * 0.001, v * 0.001, np.ones_like(u)), -1)
        z = np.ones((H, W), np.float32)
        z[50, 50] = 0
        rgb = np.full((H, W, 3), 255, np.uint8)
        f = features(rgb, xyz, z, z * 0.25)
        np.testing.assert_allclose(f[:, 5, 5], [1, 1, 1, 0.5, 0.5, 1])
        np.testing.assert_array_equal(f[3:, 50, 50], 0)
        f = features(rgb, xyz[..., ::-1], z, z)
        self.assertEqual(f[5, 5, 5], 0)
        self.assertLessEqual(f[4].max(), 1.5)

    def test_obb(self):
        r = Rotation.from_euler("z", 45, degrees=True).as_matrix()
        box = (np.array([0.5, 0.4, 0.8]), r, np.array([0.09, 0.01, 0.015]))
        pts = [[0.5, 0.4, 0.8], [0.54, 0.44, 0.8], [0.54, 0.36, 0.8], [0.5, 0.4, 0.82]]
        np.testing.assert_array_equal(robot_self_filter(np.array(pts), [box]), [1, 1, 0, 0])

    def test_low_wrist_and_true_slip(self):
        x, y = np.meshgrid(np.linspace(0.4, 0.8, 180), np.linspace(0.1, 0.4, 150))
        z = 0.62 + 0.30 + 0.0075 + 0.17 * (0.1518 - abs(y - 0.25))
        bottom = np.column_stack([a.ravel() for a in (x, y, z)])
        top = bottom + [0, 0, 0.006 * np.hypot(1, 0.17)]
        origins = {"left": np.array([0.3, 0.25, 0.81]), "right": np.array([1.0, 0.25, 0.81])}
        clouds = {"head": top, "left": bottom, "right": bottom + [0, 0, 0.008]}
        obj = VisualCarton(lambda: clouds, True, table_z=0.62, camera_origins=origins)
        self.assertFalse(obj.consistency["left"]["flagged"])
        self.assertTrue(obj.consistency["right"]["flagged"])
        self.assertEqual(len(obj.consistency["left"]["planes"]), 2)
        np.testing.assert_allclose(obj._views()["left"][:, 2], z.ravel())

    def test_non_default_table(self):
        x, y = np.meshgrid(np.linspace(0.4, 0.8, 180), np.linspace(0.1, 0.4, 150))
        z = 0.62 + 0.30 + 0.0135 + 0.17 * np.minimum(y - 0.1, 0.4 - y)
        model, center = localize(np.column_stack([a.ravel() for a in (x, y, z)]), table_z=0.62)
        self.assertEqual(model[:3], (0.4, 0.3, 0.3))
        np.testing.assert_allclose(center, [0.6, 0.25], atol=0.003)


if __name__ == "__main__":
    unittest.main()
