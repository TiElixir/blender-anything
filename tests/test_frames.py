"""Frame k must be the picture filmed at (k - 1) / fps seconds: the solver and the camera path both count on it."""
import argparse, contextlib, io, os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'skills', 'blender-anything', 'scripts'))
import frames


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class Timing(unittest.TestCase):
    def check(self, rate, fps):
        with tempfile.TemporaryDirectory() as d:
            n = int(3 * rate); clip = os.path.join(d, 'clip.mp4'); grey = 20 + 2 * np.arange(n)      # each film frame is a shade brighter than the last
            film = np.broadcast_to(grey[:, None, None], (n, 64, 64)).astype(np.uint8).tobytes()
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'gray', '-s', '64x64', '-r', str(rate), '-i', '-', '-pix_fmt', 'yuv420p', '-crf', '4', clip], input=film, check=True)
            with contextlib.redirect_stdout(io.StringIO()): frames.extract(argparse.Namespace(video=clip, dir=os.path.join(d, 'f'), fps=fps))
            for k in range(1, int(3 * fps)):
                shot = (np.asarray(frames.load(os.path.join(d, 'f'), k).convert('L'), float).mean() - 20) / 2 / rate
                self.assertLess(abs(shot - (k - 1) / fps), 1.5 / rate, f'frame {k}')

    def test_four_a_second_from_thirty(self): self.check(30, 4)

    def test_two_a_second_from_twenty_four(self): self.check(24, 2)


@unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'), 'needs ffmpeg')
class Rerun(unittest.TestCase):
    def test_fewer_frames_leave_no_old_ones(self):
        with tempfile.TemporaryDirectory() as d:
            clip = os.path.join(d, 'clip.mp4'); out = os.path.join(d, 'f')
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=64x64:rate=24:duration=3', '-pix_fmt', 'yuv420p', clip], check=True)
            with contextlib.redirect_stdout(io.StringIO()): frames.extract(argparse.Namespace(video=clip, dir=out, fps=4))
            self.assertEqual(len(os.listdir(out)), 12)
            for name in ['notes.txt', 'f_040_points.jpg', 'f_old.jpg']: open(os.path.join(out, name), 'w').close()
            said = io.StringIO()
            with contextlib.redirect_stdout(said): frames.extract(argparse.Namespace(video=clip, dir=out, fps=2))
            self.assertEqual(sorted(os.listdir(out)), sorted([f'f_{k:03d}.jpg' for k in range(1, 7)] + ['notes.txt', 'f_040_points.jpg', 'f_old.jpg']))
            self.assertTrue(said.getvalue().startswith('6 frames'), said.getvalue())

    def test_a_failed_extraction_keeps_the_frames_there_were(self):
        with tempfile.TemporaryDirectory() as d:
            clip = os.path.join(d, 'clip.mp4'); out = os.path.join(d, 'f')
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=64x64:rate=24:duration=3', '-pix_fmt', 'yuv420p', clip], check=True)
            with contextlib.redirect_stdout(io.StringIO()): frames.extract(argparse.Namespace(video=clip, dir=out, fps=4))
            real = subprocess.run

            def ffmpeg_fails(cmd, *args, **kwargs):
                if cmd[0] == 'ffmpeg': raise subprocess.CalledProcessError(1, cmd)
                return real(cmd, *args, **kwargs)

            with mock.patch.object(frames.subprocess, 'run', ffmpeg_fails), self.assertRaises(subprocess.CalledProcessError):
                frames.extract(argparse.Namespace(video=clip, dir=out, fps=2))
            self.assertEqual(sorted(os.listdir(out)), [f'f_{k:03d}.jpg' for k in range(1, 13)])


class StagedFrames(unittest.TestCase):
    def check_failed_rerun(self, first):
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / 'f_001.jpg'
            frames.Image.new('RGB', (8, 8), 'blue').save(old)
            original = old.read_bytes()

            def run(cmd, **kwargs):
                if cmd[0] == 'ffprobe':
                    info = '{"streams":[{"codec_type":"video"}],"format":{"duration":"1"}}'
                    return subprocess.CompletedProcess(cmd, 0, stdout=info)
                self.assertEqual(cmd[0], 'ffmpeg')
                if first is not None:
                    Path(cmd[-1]).with_name('f_001.jpg').write_bytes(first)
                return subprocess.CompletedProcess(cmd, 0)

            with mock.patch.object(frames.subprocess, 'run', run), self.assertRaises(OSError):
                frames.extract(argparse.Namespace(video='clip.mp4', dir=d, fps=4))
            self.assertEqual(os.listdir(d), [old.name])
            self.assertEqual(old.read_bytes(), original)

    def test_empty_output_keeps_previous_frames(self): self.check_failed_rerun(None)

    def test_unreadable_first_frame_keeps_previous_frames(self): self.check_failed_rerun(b'broken')


class Sheets(unittest.TestCase):
    def test_every_sheet_preserves_the_output_path(self):
        cases = [
            ('work', 'sheet.jpg', 'sheet'),
            ('my.room', 'sheet.jpg', 'sheet'),
            ('./work', 'sheet.png', 'sheet'),
            ('work/../work', 'sheet.jpg', 'sheet'),
            ('work', 'room.overview.jpg', 'room.overview'),
        ]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fd = root / 'frames'; fd.mkdir()
            for k in range(1, 8):
                frames.Image.new('RGB', (16, 16), (k * 30, 0, 0)).save(fd / f'f_{k:03d}.jpg')
            cwd = os.getcwd()
            try:
                os.chdir(d)
                for folder, name, stem in cases:
                    with self.subTest(folder=folder, name=name):
                        Path(folder).mkdir(parents=True, exist_ok=True)
                        ext = os.path.splitext(name)[1]
                        out = folder + '/' + name
                        said = io.StringIO()
                        with contextlib.redirect_stdout(said):
                            frames.sheet(argparse.Namespace(dir=str(fd), out=out, every=1, cols=1, width=16))
                        expected = [out, f'{folder}/{stem}_2{ext}', f'{folder}/{stem}_3{ext}']
                        self.assertEqual(said.getvalue().splitlines(), expected)
                        for path in expected:
                            with frames.Image.open(path) as im:
                                self.assertEqual(im.format, 'PNG' if ext == '.png' else 'JPEG')
                        for path in expected: os.remove(path)
            finally:
                os.chdir(cwd)


if __name__ == '__main__': unittest.main()
