"""``python manage.py check_setup`` - verify the machine is ready to run SentinelAI.

Prints OK / WARN / FAIL for every requirement and exits with an error only when
something essential is missing, so problems show up here instead of halfway
through a live demo.
"""
import importlib.util
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from detection.services.media_tools import find_ffmpeg

OK, WARN, FAIL = "OK", "WARN", "FAIL"


@dataclass
class Check:
    status: str
    name: str
    detail: str = ""
    fix: str = ""


def check_python() -> Check:
    v = sys.version_info
    label = f"{v.major}.{v.minor}.{v.micro}"
    if (3, 10) <= (v.major, v.minor) <= (3, 12):
        return Check(OK, "Python", label)
    return Check(WARN, "Python", label,
                 "TensorFlow/Ultralytics are most reliable on Python 3.10-3.12.")


def check_packages() -> list[Check]:
    packages = {
        "cv2": "opencv-python-headless", "numpy": "numpy", "PIL": "Pillow",
        "ultralytics": "ultralytics", "tensorflow": "tensorflow",
    }
    results = []
    for module, pip_name in packages.items():
        if importlib.util.find_spec(module):
            results.append(Check(OK, f"Package {pip_name}"))
        else:
            results.append(Check(FAIL, f"Package {pip_name}", "not installed",
                                 "Run: pip install -r requirements.txt"))
    return results


def check_models() -> list[Check]:
    results = []
    for label, path in (("Weapon model", settings.WEAPON_MODEL_PATH),
                        ("Violence model", settings.VIOLENCE_MODEL_PATH)):
        path = Path(path)
        if path.is_file():
            results.append(Check(OK, label, f"{path.name} ({path.stat().st_size / 1_048_576:.1f} MB)"))
        else:
            level = WARN if not settings.DETECTION.get("ENABLED", True) else FAIL
            results.append(Check(level, label, f"not found: {path}",
                                 "Copy the file into the models/ folder (see models/README.md)."))
    return results


def check_converter() -> Check:
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        return Check(OK, "Video converter (ffmpeg)", ffmpeg)
    return Check(WARN, "Video converter (ffmpeg)", "not found",
                 "Run: pip install imageio-ffmpeg  (clips may not play in browsers without it)")


def check_h264_writer() -> Check:
    try:
        import cv2
    except ImportError:
        return Check(WARN, "OpenCV H.264 encoder", "OpenCV missing")
    with tempfile.TemporaryDirectory() as tmp:
        writer = cv2.VideoWriter(str(Path(tmp) / "t.mp4"), cv2.VideoWriter_fourcc(*"avc1"), 20, (64, 64))
        ok = writer.isOpened()
        writer.release()
    if ok:
        return Check(OK, "OpenCV H.264 encoder", "available (clips are written browser-ready)")
    return Check(OK, "OpenCV H.264 encoder", "not available - clips are converted with ffmpeg instead")


def check_webcam(index: int) -> Check:
    try:
        import cv2
    except ImportError:
        return Check(WARN, f"Webcam {index}", "OpenCV missing")
    cap = cv2.VideoCapture(index)
    try:
        if cap.isOpened() and cap.read()[0]:
            return Check(OK, f"Webcam {index}", "opens and delivers frames")
        return Check(WARN, f"Webcam {index}", "cannot be opened",
                     "Close apps that use the camera (Zoom, Camera app) or try another index; "
                     "you can still use video files or RTSP cameras.")
    finally:
        cap.release()


class Command(BaseCommand):
    help = "Check that models, packages, converter and camera are ready to run SentinelAI."

    def add_arguments(self, parser):
        parser.add_argument("--camera", type=int, default=0, help="Webcam index to test (default 0).")
        parser.add_argument("--skip-camera", action="store_true", help="Do not try to open a webcam.")

    def handle(self, *args, **opts):
        checks = [check_python(), *check_packages(), *check_models(), check_converter(), check_h264_writer()]
        if not opts["skip_camera"]:
            checks.append(check_webcam(opts["camera"]))

        colours = {OK: self.style.SUCCESS, WARN: self.style.WARNING, FAIL: self.style.ERROR}
        self.stdout.write("")
        for c in checks:
            line = f"[{c.status:<4}] {c.name}" + (f" - {c.detail}" if c.detail else "")
            self.stdout.write(colours[c.status](line))
            if c.fix and c.status != OK:
                self.stdout.write(f"         -> {c.fix}")
        self.stdout.write("")

        failures = [c for c in checks if c.status == FAIL]
        if failures:
            raise CommandError(f"{len(failures)} required item(s) missing. Fix the FAIL lines above and run again.")
        warnings = sum(c.status == WARN for c in checks)
        self.stdout.write(self.style.SUCCESS(
            "Ready to go." + (f" ({warnings} warning(s) - see above)" if warnings else "")))
