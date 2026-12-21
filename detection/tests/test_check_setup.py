from io import StringIO
from unittest import mock

from django.core.management import CommandError, call_command
from django.test import SimpleTestCase, override_settings

from detection.management.commands import check_setup as cs

from .helpers import TempMediaMixin


class CheckSetupTests(TempMediaMixin, SimpleTestCase):
    def run_cmd(self, *args):
        out = StringIO()
        call_command("check_setup", "--skip-camera", *args, stdout=out)
        return out.getvalue()

    def _models(self, weapon=True, violence=True):
        w, v = self._tmp / "best.pt", self._tmp / "violence.keras"
        if weapon:
            w.write_bytes(b"x" * 10)
        if violence:
            v.write_bytes(b"x" * 10)
        return override_settings(WEAPON_MODEL_PATH=w, VIOLENCE_MODEL_PATH=v)

    def test_everything_present_reports_ready(self):
        with self._models(), mock.patch.object(cs.importlib.util, "find_spec", return_value=object()):
            out = self.run_cmd()
        self.assertIn("Ready to go", out)
        self.assertNotIn("[FAIL]", out)

    def test_missing_model_fails_with_fix_hint(self):
        with self._models(weapon=False), mock.patch.object(cs.importlib.util, "find_spec", return_value=object()):
            with self.assertRaises(CommandError):
                self.run_cmd()

    def test_missing_model_is_only_a_warning_when_detection_disabled(self):
        detection = {**cs.settings.DETECTION, "ENABLED": False}
        with self._models(weapon=False, violence=False), override_settings(DETECTION=detection), \
             mock.patch.object(cs.importlib.util, "find_spec", return_value=object()):
            out = self.run_cmd()
        self.assertIn("[WARN] Weapon model", out)
        self.assertIn("Ready to go", out)

    def test_missing_package_fails(self):
        with self._models(), mock.patch.object(cs.importlib.util, "find_spec", return_value=None):
            with self.assertRaises(CommandError):
                self.run_cmd()

    def test_missing_converter_is_a_warning(self):
        with self._models(), mock.patch.object(cs.importlib.util, "find_spec", return_value=object()), \
             mock.patch.object(cs, "find_ffmpeg", return_value=None):
            out = self.run_cmd()
        self.assertIn("[WARN] Video converter", out)
        self.assertIn("pip install imageio-ffmpeg", out)
