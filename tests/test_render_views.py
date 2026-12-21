"""render_views.py --raw must leave only this run's renders, since fit_look.py fits against every r_*.npy it finds."""
import os, runpy, sys, tempfile, types, unittest
from unittest import mock

SCRIPT = os.path.join(os.path.dirname(__file__), '..', 'skills', 'blender-anything', 'scripts', 'blender', 'render_views.py')


def run(*args):
    ns = types.SimpleNamespace
    scene = ns(cycles=ns(samples=0), render=ns(resolution_percentage=0), view_settings=ns(), timeline_markers=[], animation_data_clear=lambda: None)
    bpy = ns(context=ns(scene=scene), data=ns(objects=[]))
    kit = ns(scale_haze=lambda *_: None, use_gpu=lambda: 'CPU')
    with mock.patch.dict(sys.modules, {'bpy': bpy, 'kit': kit}), mock.patch.object(sys, 'argv', ['blender', '--', *args]), mock.patch('builtins.print'):
        runpy.run_path(SCRIPT, run_name='__main__')


class Raw(unittest.TestCase):
    def test_raw_removes_renders_of_an_earlier_run(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ['r_001.npy', 'r_007.npy', 'r_002.png', 'notes.txt']: open(os.path.join(d, name), 'w').close()
            run(d, '--raw')
            self.assertEqual(sorted(os.listdir(d)), ['notes.txt', 'r_002.png'])

    def test_without_raw_nothing_is_removed(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ['r_001.npy', 'r_002.png']: open(os.path.join(d, name), 'w').close()
            run(d, '--frames', '2')
            self.assertEqual(sorted(os.listdir(d)), ['r_001.npy', 'r_002.png'])


if __name__ == '__main__': unittest.main()
