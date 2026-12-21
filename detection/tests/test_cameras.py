from django.core.exceptions import ValidationError
from django.test import TestCase
from django.urls import reverse

from detection.models import Camera
from detection.validators import is_file_source, resolve_camera_source, validate_camera_source

from .helpers import TempMediaMixin, make_camera, make_user


class SourceValidationTests(TempMediaMixin, TestCase):
    def test_valid_sources(self):
        (self.samples / "demo.mp4").write_bytes(b"x")
        for value in ("0", "3", "rtsp://192.168.1.10:554/stream", "http://cam.local/video", "demo.mp4"):
            validate_camera_source(value)

    def test_invalid_sources(self):
        for value in ("", "   ", "10", "ftp://host/x", "file:///etc/passwd", "rtsp://", "missing.mp4",
                      "../../etc/passwd", "/etc/passwd", "..\\..\\secret"):
            with self.assertRaises(ValidationError, msg=value):
                validate_camera_source(value)

    def test_path_traversal_outside_sample_folder_is_blocked(self):
        secret = self._tmp / "secret.txt"
        secret.write_text("top secret")
        with self.assertRaises(ValidationError):
            validate_camera_source("../secret.txt")

    def test_resolution(self):
        (self.samples / "demo.mp4").write_bytes(b"x")
        self.assertEqual(resolve_camera_source("2"), 2)
        self.assertEqual(resolve_camera_source("rtsp://h/x"), "rtsp://h/x")
        self.assertEqual(resolve_camera_source("demo.mp4"), str((self.samples / "demo.mp4").resolve()))
        self.assertTrue(is_file_source("demo.mp4"))
        self.assertFalse(is_file_source("0"))


class CameraViewTests(TempMediaMixin, TestCase):
    def setUp(self):
        super().setUp()
        self.alice, self.bob = make_user("alice"), make_user("bob")
        self.client.force_login(self.alice)

    def test_add_camera(self):
        res = self.client.post(reverse("cameras"), {"name": "Garage", "source": "rtsp://10.0.0.5/live"})
        self.assertRedirects(res, reverse("cameras"))
        self.assertTrue(Camera.objects.filter(user=self.alice, name="Garage").exists())

    def test_invalid_source_is_rejected(self):
        res = self.client.post(reverse("cameras"), {"name": "Bad", "source": "/etc/passwd"})
        self.assertEqual(res.status_code, 200)
        self.assertFalse(Camera.objects.filter(name="Bad").exists())

    def test_duplicate_name_rejected_per_user_but_allowed_across_users(self):
        make_camera(self.alice, "Door")
        res = self.client.post(reverse("cameras"), {"name": "door", "source": "0"})
        self.assertEqual(res.status_code, 200)
        make_camera(self.bob, "Door")  # different owner: fine

    def test_cannot_delete_or_watch_someone_elses_camera(self):
        make_camera(self.alice, "Mine")
        cam = make_camera(self.bob)
        self.assertEqual(self.client.post(reverse("delete_camera", args=[cam.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("live_camera", args=[cam.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("video_feed", args=[cam.pk])).status_code, 404)
        self.assertEqual(self.client.get(reverse("camera_status", args=[cam.pk])).status_code, 404)

    def test_live_creates_a_default_camera_for_accounts_without_one(self):
        self.assertFalse(Camera.objects.filter(user=self.alice).exists())
        res = self.client.get(reverse("live"))
        self.assertEqual(res.status_code, 200)
        cam = Camera.objects.get(user=self.alice)
        self.assertEqual((cam.name, cam.source), ("Default webcam", "0"))
        self.client.get(reverse("live"))                  # second visit must not duplicate
        self.assertEqual(Camera.objects.filter(user=self.alice).count(), 1)

    def test_live_pages_for_existing_camera(self):
        cam = make_camera(self.alice)
        self.assertEqual(self.client.get(reverse("live")).status_code, 200)
        self.assertEqual(self.client.get(reverse("live_camera", args=[cam.pk])).status_code, 200)
        self.assertEqual(Camera.objects.filter(user=self.alice).count(), 1)

    def test_status_of_idle_camera(self):
        cam = make_camera(self.alice)
        res = self.client.get(reverse("camera_status", args=[cam.pk]))
        self.assertEqual(res.json()["status"], "stopped")
        self.assertFalse(res.json()["alert"])
