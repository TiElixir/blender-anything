"""render_views.py --raw must leave only this run's renders, since fit_look.py fits against every r_*.npy it finds."""
import os, runpy, sys, tempfile, types, unittest
import numpy as np
from unittest import mock

SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'skills', 'blender-anything', 'scripts', 'blender', 'render_views.py')


class Pixels(list):
    def foreach_get(self, x): x[:] = 0.5


class Camera(dict):
    type = 'CAMERA'

    def __init__(self, frame): super().__init__(frame=frame, res_x=2, res_y=2)


def run(*args, frames=(), crash_at=None):
    ns = types.SimpleNamespace
    scene = ns(cycles=ns(samples=0), render=ns(resolution_percentage=0, image_settings=ns(), filepath=''), view_settings=ns(), timeline_markers=[], animation_data_clear=lambda: None)

    def render(write_still):
        if crash_at is not None and scene.camera['frame'] == crash_at: raise RuntimeError('render crashed')
        open(scene.render.filepath + '.exr', 'w').close()

    bpy = ns(context=ns(scene=scene), data=ns(objects=[Camera(f) for f in frames], images=ns(load=lambda _: ns(pixels=Pixels([0.0] * 16), size=(2, 2)), remove=lambda _: None)), ops=ns(render=ns(render=render)))
    kit = ns(scale_haze=lambda *_: None, use_gpu=lambda: 'CPU')
    with mock.patch.dict(sys.modules, {'bpy': bpy, 'kit': kit}), mock.patch.object(sys, 'argv', ['blender', '--', *args]), mock.patch('builtins.print'):
        runpy.run_path(SCRIPT, run_name='__main__')


class Raw(unittest.TestCase):
    def touch(self, d, *names):
        for name in names: open(os.path.join(d, name), 'w').close()

    def test_a_full_raw_run_replaces_the_renders_of_an_earlier_run(self):
        with tempfile.TemporaryDirectory() as d:
            self.touch(d, 'r_001.npy', 'r_007.npy', 'r_002.png', 'r_012_old.npy', 'notes.txt')
            run(d, '--raw', frames=(1, 2))
            self.assertEqual(sorted(os.listdir(d)), ['notes.txt', 'r_001.npy', 'r_002.npy', 'r_002.png', 'r_012_old.npy'])
            self.assertEqual(np.load(os.path.join(d, 'r_001.npy')).shape, (2, 2, 3))

    def test_raw_with_some_frames_redoes_only_those(self):
        with tempfile.TemporaryDirectory() as d:
            self.touch(d, 'r_001.npy', 'r_002.npy', 'r_003.npy')
            run(d, '--raw', '--frames', '2', frames=(1, 2, 3))
            self.assertEqual(sorted(os.listdir(d)), ['r_001.npy', 'r_002.npy', 'r_003.npy'])
            self.assertEqual(os.path.getsize(os.path.join(d, 'r_001.npy')), 0)
            self.assertEqual(np.load(os.path.join(d, 'r_002.npy')).shape, (2, 2, 3))

    def test_a_raw_run_that_crashes_keeps_the_renders_there_were(self):
        with tempfile.TemporaryDirectory() as d:
            self.touch(d, 'r_001.npy', 'r_002.npy')
            with self.assertRaises(RuntimeError): run(d, '--raw', frames=(1, 2), crash_at=2)
            self.assertEqual(sorted(os.listdir(d)), ['r_001.npy', 'r_002.npy'])
            self.assertEqual(os.path.getsize(os.path.join(d, 'r_001.npy')), 0)

    def test_without_raw_nothing_is_removed(self):
        with tempfile.TemporaryDirectory() as d:
            self.touch(d, 'r_001.npy', 'r_002.png')
            run(d, '--frames', '2')
            self.assertEqual(sorted(os.listdir(d)), ['r_001.npy', 'r_002.png'])


if __name__ == '__main__': unittest.main()
