import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
from django.contrib.auth.models import User
from django.core.files.base import ContentFile
from django.test import override_settings

from detection.models import Camera, Event

PASSWORD = "S7rong-Passw0rd!"


class TempMediaMixin:
    """Point MEDIA_ROOT (and the sample-video folder) at throw-away folders."""

    def setUp(self):
        super().setUp()
        self._tmp = Path(tempfile.mkdtemp(prefix="cctv_test_"))
        (self._tmp / "media").mkdir()
        (self._tmp / "samples").mkdir()
        self._override = override_settings(
            MEDIA_ROOT=self._tmp / "media", CAMERA_FILE_ROOT=self._tmp / "samples"
        )
        self._override.enable()
        self.media_root = self._tmp / "media"
        self.samples = self._tmp / "samples"

    def tearDown(self):
        self._override.disable()
        shutil.rmtree(self._tmp, ignore_errors=True)
        super().tearDown()


def make_user(name="alice", email=None):
    return User.objects.create_user(username=name, email=email or f"{name}@example.com", password=PASSWORD)


def make_camera(user, name="Front door", source="0"):
    return Camera.objects.create(user=user, name=name, source=source)


def tiny_jpeg() -> bytes:
    ok, buf = cv2.imencode(".jpg", np.zeros((24, 32, 3), np.uint8))
    assert ok
    return buf.tobytes()


def make_event(user, camera=None, event_type="weapon", video_bytes=b"0123456789" * 100):
    event = Event(user=user, camera=camera, event_type=event_type, confidence=0.9)
    event.screenshot.save("shot.jpg", ContentFile(tiny_jpeg()), save=False)
    event.video.save("clip.mp4", ContentFile(video_bytes), save=False)
    event.save()
    return event


def write_test_video(path: Path, frames=80, size=(160, 120), fps=20):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened()
    for i in range(frames):
        img = np.full((size[1], size[0], 3), (i * 3) % 255, np.uint8)
        writer.write(img)
    writer.release()
