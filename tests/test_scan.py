"""Scan tests on made-up scans of the night-room example, whose every size is known.

The scan is the room and its furniture as a noisy triangle mesh, turned and shifted so it starts nowhere near the
solve. No Blender and no RealityScan needed.
"""
import contextlib, copy, io, math, os, shutil, struct, sys, tempfile, unittest
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'skills', 'blender-anything', 'scripts')]
import measure
import scan
from solve_scene import cam_R, project, solve

EXAMPLE = os.path.join(HERE, '..', 'examples', 'night-room')
read = lambda *p: scan.load(os.path.join(*p))
MOVE_R, MOVE_T = scan.rz(math.radians(130)), np.array([3.0, -2.0, 1.1])          # where the made-up scanner put its origin


def made_up_scan(truth, noise=.004, step=.08):
    """Room and furniture as triangles facing into the open, in the scanner's own frame."""
    V, F = [], []; rng = np.random.default_rng(3)

    def quad(a, b, c, d):
        a, b, c, d = map(np.array, (a, b, c, d)); nu, nv = (max(1, int(np.linalg.norm(e) / step)) for e in (b - a, d - a)); base = len(V)
        for j in range(nv + 1):
            for i in range(nu + 1): u, v = i / nu, j / nv; V.append((a + u * (b - a)) * (1 - v) + (d + u * (c - d)) * v)
        for j in range(nv):
            for i in range(nu): p = base + j * (nu + 1) + i; F.extend([(p, p + 1, p + nu + 2), (p, p + nu + 2, p + nu + 1)])
    C = [np.array([*c, 0.0]) for c in truth['room']['corners']]; H = np.array([0, 0, truth['room']['height']])
    for i in range(4): a, b = C[i], C[(i + 1) % 4]; quad(a, a + H, b + H, b)
    quad(*C); quad(*[c + H for c in C[::-1]])
    for name in ('desk', 'bed', 'crate', 'cabinet'):
        p = [truth['points'][f'{name}.{i}'] for i in range(8)]
        for f in ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)): quad(*(p[i] for i in f))
    V = np.array(V) + rng.normal(0, noise, (len(V), 3))
    return V @ MOVE_R.T + MOVE_T, np.array(F)


def run(*args):
    said = io.StringIO()
    with contextlib.redirect_stdout(said): scan.main([str(a) for a in args])
    return said.getvalue()


class PlyFaces(unittest.TestCase):
    def test_wall_with_material_and_texture_coordinates_before_indices(self):
        # A 2 m square with one material and four UV pairs on its only face.
        vertices = [(0, 0, 0), (2, 0, 0), (2, 0, 2), (0, 0, 2)]
        face = (3, 8, 0, 0, 1, 0, 1, 1, 0, 1, 4, 0, 1, 2, 3)
        for fmt in ('ascii', 'binary_little_endian', 'binary_big_endian'):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as folder:
                path = os.path.join(folder, 'wall.ply')
                with open(path, 'wb') as f:
                    f.write((f'ply\nformat {fmt} 1.0\nelement vertex 4\nproperty float x\n'
                             'property float y\nproperty float z\nelement face 1\nproperty uchar material_index\n'
                             'property list uchar float texcoord\nproperty list uchar int vertex_indices\nend_header\n').encode())
                    if fmt == 'ascii':
                        for row in [*vertices, face]: f.write((' '.join(map(str, row)) + '\n').encode())
                    else:
                        endian = '<' if fmt == 'binary_little_endian' else '>'
                        for v in vertices: f.write(struct.pack(endian + '3f', *v))
                        f.write(struct.pack(endian + 'BB8fB4i', *face))
                _, triangles, _ = scan.read_ply(path)
                np.testing.assert_array_equal(triangles, [[0, 1, 2], [0, 2, 3]])


class Scans(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(); cls.truth, cls.scene = read(EXAMPLE, 'truth.json'), read(EXAMPLE, 'scene.json'); cls.V, cls.F = made_up_scan(cls.truth)
        scan.write_ply(cls.path('room.ply'), cls.V, cls.F); cls.said = run('prepare', cls.path('room.ply'), cls.path('scan')); cls.info = read(cls.dir, 'scan', 'scan.json')
        cls.sol = solve(cls.scene, lambda *_: None); cls.write('solution.json', cls.sol)

    @classmethod
    def tearDownClass(cls): shutil.rmtree(cls.dir, ignore_errors=True)

    @classmethod
    def path(cls, *p): return os.path.join(cls.dir, *p)

    @classmethod
    def write(cls, name, data): scan.save(cls.path(name), data)

    def height(self, info): return next(r['value'] for r in info['distances'] if {r['a'], r['b']} == {'floor', 'ceiling'})

    def lengths(self, sol): C = np.array(sol['room']['corners']); return np.linalg.norm(C - np.roll(C, -1, 0), axis=1)

    def test_surfaces_are_found_at_their_real_sizes(self):
        kinds = [q['type'] for q in self.info['surfaces'].values()]; self.assertEqual(kinds.count('floor'), 1); self.assertEqual(kinds.count('ceiling'), 1); self.assertGreaterEqual(kinds.count('wall'), 4)
        self.assertAlmostEqual(self.height(self.info), 2.75, delta=.01); self.assertTrue(any(abs(r['value'] - 4.6) < .015 for r in self.info['distances']), self.said)       # west to east

    def test_align_lays_the_scan_on_the_solve(self):
        said = run('align', self.path('scan'), self.path('solution.json')); self.assertNotIn('AMBIGUOUS', said); al = read(self.dir, 'scan', 'aligned.json'); self.assertAlmostEqual(al['scale'], 1, delta=.015)
        P = np.load(self.path('scan', 'aligned.npz'))['P']; C = np.array(self.truth['room']['corners'])
        for i in range(4):                                                     # the middle of every true wall has scan on it
            X = [*(C[i] + C[(i + 1) % 4]) / 2, 2.2]; self.assertLess(np.linalg.norm(P - X, axis=1).min(), .06, said)

    def test_positions_can_be_read_off_the_scan(self):
        """A pixel on a marked thing, sent through the solved camera, lands on it in the aligned scan."""
        run('align', self.path('scan'), self.path('solution.json')); s = measure.Scene(self.path('solution.json')); s.use_scan(self.path('scan')); errors = []
        for name, p in list(self.scene['points'].items())[::6]:
            f, px = next(iter(p['obs'].items()))
            if name not in self.truth['points'] or int(f) not in s.cam: continue
            with contextlib.redirect_stdout(io.StringIO()): X = s.scan(name, int(f), px)[0]
            if X is not None: errors.append(np.linalg.norm(X - self.truth['points'][name]))
        self.assertGreater(len(errors), 12); self.assertLess(np.median(errors), .05)

    def test_a_scan_gives_a_video_its_size(self):
        """Nothing of known size in the video, and every starting guess 15% too big: the scan has to fix it."""
        cfg = copy.deepcopy(self.scene); del cfg['grids']; big = 1.15
        cfg['room']['corners'] = [[v * big for v in c] for c in cfg['room']['corners']]; cfg['room']['height'] *= big
        cfg['cameras'] = {f: [*(np.array(g[:3]) * big), *g[3:]] for f, g in cfg['cameras'].items()}
        for p in cfg['points'].values():
            if 'init' in p: p['init'] = [v * big for v in p['init']]
        true = self.lengths({'room': self.truth['room']}); first = solve(cfg, lambda *_: None); self.assertGreater(np.median(self.lengths(first) / true), 1.05)
        self.write('unsized.json', cfg); self.write('first.json', first); shutil.copytree(self.path('scan'), self.path('scan2'))
        run('align', self.path('scan2'), self.path('first.json')); said = run('feed', self.path('scan2'), self.path('unsized.json'), self.path('first.json'), self.path('fed.json')); self.assertIn('scan distances', said)
        log = []; second = solve(read(self.dir, 'fed.json'), log.append); np.testing.assert_allclose(self.lengths(second) / true, 1, atol=.015); self.assertNotIn('SCALE IS A GUESS', ' '.join(log))

    def test_a_known_size_in_the_video_wins(self):
        run('align', self.path('scan'), self.path('solution.json')); self.write('scene.json', self.scene)
        said = run('feed', self.path('scan'), self.path('scene.json'), self.path('solution.json'), self.path('kept.json')); self.assertIn('which wins', said)
        self.assertFalse(read(self.dir, 'kept.json')['relations'])

    def test_photo_scan_has_no_size_until_given_one(self):
        """Arbitrary units and the metres-wide triangles photogrammetry adds over unseen space."""
        V = np.concatenate([self.V * .37, np.array([[-9, -9, 9], [9, -9, 9], [9, 9, 9]])]); F = np.concatenate([self.F, [[len(V) - 3, len(V) - 2, len(V) - 1]]])
        scan.write_ply(self.path('photo.ply'), V, F)
        with open(self.path('photo.ply'), 'r+b') as f: b = f.read(); f.seek(0); f.write(b.replace(b'ply\n', b'ply\ncomment Created in RealityScan\n', 1))
        said = run('prepare', self.path('photo.ply'), self.path('photo')); info = read(self.dir, 'photo', 'scan.json'); self.assertEqual(info['kind'], 'photo'); self.assertFalse(info['to_scale']); self.assertIn('NOT TO SCALE', said); self.assertGreater(info['filler_share'], .3)
        run('prepare', self.path('photo.ply'), self.path('photo'), '--known', 'floor:ceiling=2.75'); info = read(self.dir, 'photo', 'scan.json'); self.assertTrue(info['to_scale']); self.assertTrue(any(abs(r['value'] - 4.6) < .03 for r in info['distances']))

    def test_reads_a_y_up_obj_and_ascii_ply(self):
        Y = self.V[:, [0, 2, 1]] * [1, 1, -1]                                  # z up -> y up, the way phone apps write OBJ
        with open(self.path('room.obj'), 'w') as f: f.writelines(f'v {x:.5f} {y:.5f} {z:.5f}\n' for x, y, z in Y); f.writelines(f'f {a + 1} {b + 1} {c + 1}\n' for a, b, c in self.F)
        run('prepare', self.path('room.obj'), self.path('obj')); self.assertAlmostEqual(self.height(read(self.dir, 'obj', 'scan.json')), 2.75, delta=.01)
        with open(self.path('ascii.ply'), 'w') as f:
            f.write(f'ply\nformat ascii 1.0\nelement vertex {len(self.V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(self.F)}\nproperty list uchar int vertex_indices\nend_header\n')
            f.writelines(f'{x:.5f} {y:.5f} {z:.5f}\n' for x, y, z in self.V); f.writelines(f'3 {a} {b} {c}\n' for a, b, c in self.F)
        V, F, _ = scan.read_ply(self.path('ascii.ply')); np.testing.assert_allclose(V, self.V, atol=1e-4); np.testing.assert_array_equal(F, self.F)

    def test_reads_a_las_point_cloud(self):
        """No triangles: normals come from each point's neighbours."""
        P = self.V[self.F].mean(1); P = np.concatenate([P, self.V]); h = bytearray(227); h[:4] = b'LASF'; h[24:26] = bytes((1, 2))
        struct.pack_into('<IIBHI', h, 96, 227, 0, 0, 20, len(P)); struct.pack_into('<6d', h, 131, .0001, .0001, .0001, 500000, 4000000, 100)    # survey coordinates, far from zero
        rec = np.zeros(len(P), np.dtype([('X', '<i4', 3), ('rest', 'u1', 8)])); rec['X'] = np.round(P / .0001)
        with open(self.path('cloud.las'), 'wb') as f: f.write(h); f.write(rec.tobytes())
        run('prepare', self.path('cloud.las'), self.path('las')); info = read(self.dir, 'las', 'scan.json'); self.assertAlmostEqual(self.height(info), 2.75, delta=.015)

    def test_feed_insists_on_the_solution_it_was_aligned_to(self):
        run('align', self.path('scan'), self.path('solution.json')); self.write('other.json', self.sol); self.write('scene.json', self.scene)
        with self.assertRaises(SystemExit): run('feed', self.path('scan'), self.path('scene.json'), self.path('other.json'), self.path('x.json'))

    def test_cameras_from_a_realityscan_export(self):
        """Write the truth cameras the way RealityScan would, and check they see the true points where it says."""
        W, H, f35 = 540, 960, 640 / 960 * 36; k1, k2, px, py = -.05, .01, .004, -.003; rows = ['#name,x,y,alt,yaw,pitch,roll,f_35mm,px_norm,py_norm,k1,k2,k3,k4,t1,t2']; seen = {}
        X = np.array(list(self.truth['points'].values()))
        for f, c in self.truth['cameras'].items():
            R = np.array(c['R']) @ MOVE_R.T; pos = MOVE_R @ c['pos'] + MOVE_T; M = R.T @ np.diag([1, -1, -1])           # M = rz(-yaw) rx(pitch) ry(roll)
            yaw, pitch, roll = -math.atan2(-M[0, 1], M[1, 1]), math.asin(M[2, 1]), math.atan2(-M[2, 0], M[2, 2])
            rows.append(','.join([f'f_{int(f):03d}.jpg', *(f'{v:.9f}' for v in (*pos, *np.degrees([yaw, pitch, roll]), f35, px, py, k1, k2, 0, 0, 0, 0))]))
            q = (X - c['pos']) @ np.array(c['R']).T; u = q[:, :2] / q[:, 2:]; r2 = (u ** 2).sum(1, keepdims=True)
            p = np.array([W / 2 + px * H, H / 2 + py * H]) + 640 * u * (1 + k1 * r2 + k2 * r2 ** 2); ok = (q[:, 2] > .3) & (p > 0).all(1) & (p[:, 0] < W) & (p[:, 1] < H); seen[f] = (ok, p[ok])
        with open(self.path('cameras.csv'), 'w') as f: f.write('\n'.join(rows) + '\n')
        os.makedirs(self.path('frames'), exist_ok=True); Image.new('RGB', (W, H)).save(self.path('frames', 'f_001.jpg'))
        run('cameras', self.path('scan'), self.path('cameras.csv'), self.path('rs.json'), '--frames', self.path('frames')); s = read(self.dir, 'rs.json'); self.assertEqual(len(s['cameras']), len(self.truth['cameras']))
        A, t = np.array(self.info['A']), np.array(self.info['t']); Xs = (X @ MOVE_R.T + MOVE_T) @ A.T + t; errors = []
        for f, (ok, p) in seen.items():
            c = s['cameras'][f]; errors += list(np.linalg.norm(project(s['f'], s['k1'], [W, H], c['pos'], np.array(c['R']), Xs[ok]) - p, axis=1))
            np.testing.assert_allclose(cam_R([c['yaw'], c['pitch'], c['roll']]), c['R'], atol=1e-5)
        self.assertLess(np.median(errors), 1.0); self.assertLess(np.percentile(errors, 95), 3.0)
        self.assertGreater(len(s['points']), 50)                                # scan points stand in for marks, so align and flatten work
        said = run('align', self.path('scan'), self.path('rs.json')); self.assertAlmostEqual(read(self.dir, 'scan', 'aligned.json')['scale'], 1, delta=.01, msg=said)

    def test_the_wrong_camera_file_is_refused(self):
        with open(self.path('list.csv'), 'w') as f: f.write('C:/a/f_001.jpg\nC:/a/f_002.jpg\n')
        with self.assertRaises(SystemExit): scan.read_cameras(self.path('list.csv'))


if __name__ == '__main__': unittest.main()
