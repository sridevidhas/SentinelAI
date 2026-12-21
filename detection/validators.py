"""Validation + resolution of user-supplied camera sources.

A camera "source" is one of:
  * a webcam index          ->  "0", "1", ...
  * a network stream URL    ->  rtsp://, rtsps://, http://, https://
  * a demo video file       ->  a path *inside* settings.CAMERA_FILE_ROOT

Arbitrary file paths are rejected so a user cannot make the server open (and
stream back) files outside the sample-video folder.
"""
from pathlib import Path
from urllib.parse import urlparse

from django.conf import settings
from django.core.exceptions import ValidationError

ALLOWED_SCHEMES = {"rtsp", "rtsps", "http", "https"}
MAX_WEBCAM_INDEX = 9


def _file_in_root(value: str) -> Path | None:
    root = Path(settings.CAMERA_FILE_ROOT).resolve()
    candidate = (root / value).resolve()
    if candidate.is_file() and root in candidate.parents:
        return candidate
    return None


def validate_camera_source(value: str) -> None:
    value = (value or "").strip()
    if not value:
        raise ValidationError("Camera source is required.")

    if value.isdigit():
        if int(value) > MAX_WEBCAM_INDEX:
            raise ValidationError(f"Webcam index must be between 0 and {MAX_WEBCAM_INDEX}.")
        return

    parsed = urlparse(value)
    if parsed.scheme:
        if parsed.scheme.lower() not in ALLOWED_SCHEMES or not parsed.hostname:
            raise ValidationError("Use a webcam index (0, 1, ...) or an rtsp:// / http(s):// URL.")
        return

    if _file_in_root(value) is None:
        raise ValidationError(
            "Not a webcam index or stream URL, and no such file in the sample_videos folder."
        )


def resolve_camera_source(value: str):
    """Return what cv2.VideoCapture expects: an int index, a URL, or an absolute file path."""
    value = value.strip()
    if value.isdigit():
        return int(value)
    if urlparse(value).scheme:
        return value
    path = _file_in_root(value)
    if path is None:
        raise ValidationError("Camera file source is no longer available.")
    return str(path)


def is_file_source(value: str) -> bool:
    value = value.strip()
    return not value.isdigit() and not urlparse(value).scheme
