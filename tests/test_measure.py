"""Known camera rays should give the same measurements anywhere in the scene."""
import contextlib, io, os, sys, unittest
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'skills', 'blender-anything', 'scripts'))
from measure import Scene


class CameraPair(Scene):
    def __init__(self, offset):
        # The cameras face north, 3 m apart and 1.5 m above the ground.
        self.size, self.f, self.k1 = [1280, 720], 800, 0
        R = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        self.cam = {i: (np.array([offset + x, offset, 1.5]), R) for i, x in enumerate([-1.5, 1.5], 1)}


class Triangulation(unittest.TestCase):
    def test_translation_does_not_change_depth(self):
        # At 15 m, the target is 80 px either side of centre and 40 px above it.
        for offset in (0, 2000, 500000):
            with self.subTest(offset=offset), contextlib.redirect_stdout(io.StringIO()):
                X = CameraPair(offset).tri('target', {1: [720, 320], 2: [560, 320]})
                np.testing.assert_allclose(X, [offset, offset + 15, 2.25], rtol=0, atol=1e-7)

    def test_reweighting_noisy_marks_is_translation_invariant(self):
        # Two more views at different ranges. The four rays no longer intersect exactly.
        marks = {1: (720.7, 319.6), 2: (559.8, 320.1), 3: (640.4, 330.1), 4: (639.5, 300.2)}
        def local_point(offset):
            scene = CameraPair(offset)
            for i, y in ((3, -5), (4, 5)):
                scene.cam[i] = (np.array([offset, offset + y, 1.5]), scene.cam[1][1])
            with contextlib.redirect_stdout(io.StringIO()):
                return scene.tri('target', marks) - [offset, offset, 0]

        point = local_point(0)
        np.testing.assert_allclose(point, [0, 15, 2.25], rtol=0, atol=.1)
        np.testing.assert_allclose(local_point(500000), point, rtol=0, atol=1e-7)

    def test_parallel_rays_still_warn(self):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            CameraPair(0).tri('distant', {1: [640, 360], 2: [640, 360]})
        self.assertIn('WEAK DEPTH', log.getvalue())


class SurfaceMeetings(unittest.TestCase):
    """A ray that misses a surface, meets it behind the camera, or only grazes it is not a measurement."""

    def test_at_height_refuses_missed_behind_and_grazing_rays(self):
        # Centre is horizontal and never meets z=0.76, above centre meets it behind the
        # camera, and one pixel below centre grazes it 592 m away. Well below centre is
        # an ordinary measurement and must not change.
        with contextlib.redirect_stdout(io.StringIO()):
            out = CameraPair(0).at_height('desk corner', 1, .76, (640, 360), (640, 260), (640, 361), (640, 960))
        self.assertEqual(out[:3], [None, None, None])
        np.testing.assert_allclose(out[3], [-1.5, .987, .76], rtol=0, atol=1e-3)

    def test_on_refuses_a_surface_behind_the_camera(self):
        scene = CameraPair(0)
        scene.s = {'surfaces': {'north': {'normal': [0, 1, 0], 'd': 5}, 'south': {'normal': [0, 1, 0], 'd': -5}}}
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(scene.on('switch', 1, 'south', (640, 360)), [None])
            np.testing.assert_allclose(scene.on('switch', 1, 'north', (640, 360))[0], [-1.5, 5, 1.5], rtol=0, atol=1e-9)

    def test_radius_refuses_an_axis_behind_and_a_vertical_ray(self):
        scene = CameraPair(0)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(scene.radius('round table', 1, (0, -5), (640, 360)), [None])
            self.assertEqual(scene.radius('round table', 1, (0, 5), (640, 360)), [(1.5, 1.5)])
            scene.cam[1] = (np.array([0, 0, 3.0]), np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]]))
            self.assertEqual(scene.radius('round table', 1, (0, 0), (640, 360)), [None])


if __name__ == '__main__': unittest.main()
