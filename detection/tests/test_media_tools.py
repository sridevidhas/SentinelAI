import shutil
import subprocess
from pathlib import Path
from unittest import mock

from django.test import SimpleTestCase

from detection.services import media_tools

from .helpers import TempMediaMixin, write_test_video


class FindFfmpegTests(SimpleTestCase):
    def test_prefers_system_ffmpeg(self):
        with mock.patch.object(media_tools.shutil, "which", return_value="C:/tools/ffmpeg.exe"):
            self.assertEqual(media_tools.find_ffmpeg(), "C:/tools/ffmpeg.exe")

    def test_falls_back_to_bundled_binary(self):
        fake_module = mock.Mock()
        fake_module.get_ffmpeg_exe.return_value = __file__          # any existing file
        with mock.patch.object(media_tools.shutil, "which", return_value=None), \
             mock.patch.dict("sys.modules", {"imageio_ffmpeg": fake_module}):
            self.assertEqual(media_tools.find_ffmpeg(), __file__)

    def test_none_when_nothing_available(self):
        broken = mock.Mock()
        broken.get_ffmpeg_exe.side_effect = RuntimeError("no binary")
        with mock.patch.object(media_tools.shutil, "which", return_value=None), \
             mock.patch.dict("sys.modules", {"imageio_ffmpeg": broken}):
            self.assertIsNone(media_tools.find_ffmpeg())


class TranscodeTests(TempMediaMixin, SimpleTestCase):
    def test_without_ffmpeg_the_original_is_kept(self):
        clip = self._tmp / "c.mp4"
        clip.write_bytes(b"x")
        with mock.patch.object(media_tools, "find_ffmpeg", return_value=None):
            self.assertEqual(media_tools.transcode_to_h264(clip), clip)
        self.assertTrue(clip.exists())

    def test_failed_conversion_keeps_original(self):
        clip = self._tmp / "c.mp4"
        clip.write_bytes(b"not a video")
        out = media_tools.transcode_to_h264(clip, ffmpeg=shutil.which("ffmpeg") or "ffmpeg")
        self.assertEqual(out, clip)
        self.assertTrue(clip.exists())

    def test_real_conversion_produces_h264(self):
        ffmpeg = media_tools.find_ffmpeg()
        if not ffmpeg:
            self.skipTest("no ffmpeg available")
        clip = self._tmp / "c.mp4"
        write_test_video(clip, frames=20)
        out = media_tools.transcode_to_h264(clip, ffmpeg=ffmpeg)
        self.assertNotEqual(out, clip)
        self.assertFalse(clip.exists())
        info = subprocess.run([ffmpeg, "-i", str(out)], capture_output=True, text=True).stderr
        self.assertIn("h264", info)


class RetimingTests(TempMediaMixin, SimpleTestCase):
    @staticmethod
    def _duration(ffmpeg, path):
        import re
        info = subprocess.run([ffmpeg, "-i", str(path)], capture_output=True, text=True).stderr
        h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", info).groups()
        return int(h) * 3600 + int(m) * 60 + float(s)

    def test_needs_retiming_rule(self):
        self.assertFalse(media_tools.needs_retiming(20, 20.5))
        self.assertTrue(media_tools.needs_retiming(20, 5))
        self.assertFalse(media_tools.needs_retiming(None, 5))

    def test_slow_capture_is_stretched_to_real_duration(self):
        ffmpeg = media_tools.find_ffmpeg()
        if not ffmpeg:
            self.skipTest("no ffmpeg available")
        clip = self._tmp / "c.mp4"
        write_test_video(clip, frames=40, fps=20)            # written "at 20 fps" -> 2 s
        out = media_tools.transcode_to_h264(clip, ffmpeg=ffmpeg, nominal_fps=20, real_fps=5)
        self.assertAlmostEqual(self._duration(ffmpeg, out), 8.0, delta=0.6)   # 40 frames at 5 fps

    def test_without_retiming_duration_is_unchanged(self):
        ffmpeg = media_tools.find_ffmpeg()
        if not ffmpeg:
            self.skipTest("no ffmpeg available")
        clip = self._tmp / "c.mp4"
        write_test_video(clip, frames=40, fps=20)
        out = media_tools.transcode_to_h264(clip, ffmpeg=ffmpeg)
        self.assertAlmostEqual(self._duration(ffmpeg, out), 2.0, delta=0.4)
