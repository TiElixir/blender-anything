"""Calibrate a made-up photogrammetry scan from a known shelf spacing."""
import contextlib, io, os, sys, tempfile, unittest
from unittest.mock import patch
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'skills', 'blender-anything', 'scripts'))
import scan


class KnownSpacing(unittest.TestCase):
    def test_photo_extent_uses_all_corners_of_a_triangle_fan(self):
        # The two triangles of this floor share their first corner. An unused vertex is far away.
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            path = os.path.join(work, 'floor.obj')
            with open(path, 'w') as f:
                f.write('v 0 0 0\nv 4 0 0\nv 4 2 0\nv 0 2 0\nv 1000 1000 0\nf 1 2 3 4\n')
            with patch.object(scan, 'draw_plan'), patch.object(scan, 'write_ply'):
                scan.main(['prepare', path, work, '--kind', 'photo', '--up', 'z', '--voxel', '.1'])
            info = scan.load(os.path.join(work, 'scan.json'))
            self.assertFalse(info['to_scale'])
            self.assertIn('floor', info['surfaces'])
            np.testing.assert_allclose(np.linalg.norm(info['A'], axis=0), [2, 2, 2])

    def test_known_plane_distances(self):
        # A 4 x 4 x 2.75 m room with two upward-facing shelves and a downward-facing ceiling.
        V = [[x * w, y * w, z] for w, z in ((2, 0), (1, .75), (.5, 1.35), (2, 2.75))
             for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        V += [[-2, -2, 0], [-2, 2, 0], [-2, 2, 2.75], [-2, -2, 2.75]]
        F = [[i, i + a, i + b] for i in range(0, len(V), 4) for a, b in ((1, 2), (2, 3))]
        F[6:8] = [q[::-1] for q in F[6:8]]  # ceiling
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            path = os.path.join(work, 'room.ply')
            scan.write_ply(path, np.array(V) / 4, np.array(F))  # arbitrary scan units
            args = ['prepare', path, work, '--kind', 'photo', '--voxel', '.15', '--known']
            for known in ('top-1:top-2=0.60', 'top-2:top-1=0.60', 'top-1:ceiling=2', 'floor:ceiling=2.75'):
                with self.subTest(known=known):
                    scan.main(args + [known])
                    info = scan.load(os.path.join(work, 'scan.json'))
                    height = next(r['value'] for r in info['distances'] if {r['a'], r['b']} == {'floor', 'ceiling'})
                    self.assertAlmostEqual(height, 2.75, delta=.001)
                    mesh, _, _ = scan.read_ply(os.path.join(work, 'mesh.ply'))
                    np.testing.assert_allclose(np.ptp(mesh, axis=0), [4, 4, 2.75], atol=.001)
            for known, reason in (('floor:wall-1=1.5', 'parallel'), ('top-1:top-1=0.6', 'zero separation')):
                with self.subTest(known=known), self.assertRaisesRegex(SystemExit, reason):
                    scan.main(args + [known])


if __name__ == '__main__': unittest.main()
