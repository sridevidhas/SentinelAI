import os

from django.test import TestCase
from django.urls import reverse

from detection.models import Camera, Event

from .helpers import TempMediaMixin, make_camera, make_event, make_user


class EventAccessTests(TempMediaMixin, TestCase):
    def setUp(self):
        super().setUp()
        self.alice, self.bob = make_user("alice"), make_user("bob")
        self.cam = make_camera(self.alice)
        self.event = make_event(self.alice, self.cam)

    def test_owner_can_fetch_media(self):
        self.client.force_login(self.alice)
        shot = self.client.get(reverse("event_media", args=[self.event.pk, "screenshot"]))
        self.assertEqual(shot.status_code, 200)
        self.assertEqual(shot["Content-Type"], "image/jpeg")
        video = self.client.get(reverse("event_media", args=[self.event.pk, "video"]))
        self.assertEqual(video.status_code, 200)

    def test_other_user_cannot_fetch_or_delete(self):
        self.client.force_login(self.bob)
        for kind in ("screenshot", "video"):
            self.assertEqual(self.client.get(reverse("event_media", args=[self.event.pk, kind])).status_code, 404)
        self.assertEqual(self.client.post(reverse("delete_event", args=[self.event.pk])).status_code, 404)
        self.assertTrue(Event.objects.filter(pk=self.event.pk).exists())

    def test_invalid_media_kind_404(self):
        self.client.force_login(self.alice)
        self.assertEqual(self.client.get(reverse("event_media", args=[self.event.pk, "thumbnail"])).status_code, 404)

    def test_media_is_not_publicly_routed(self):
        self.client.force_login(self.alice)
        self.assertEqual(self.client.get(self.event.video.url).status_code, 404)

    def test_video_range_requests(self):
        self.client.force_login(self.alice)
        url = reverse("event_media", args=[self.event.pk, "video"])
        res = self.client.get(url, headers={"Range": "bytes=0-9"})
        self.assertEqual(res.status_code, 206)
        self.assertEqual(res["Content-Range"], "bytes 0-9/1000")
        self.assertEqual(res.content, b"0123456789")
        res = self.client.get(url, headers={"Range": "bytes=-10"})
        self.assertEqual(res["Content-Range"], "bytes 990-999/1000")
        res = self.client.get(url, headers={"Range": "bytes=5000-"})
        self.assertEqual(res.status_code, 416)

    def test_delete_requires_post_and_removes_files(self):
        self.client.force_login(self.alice)
        shot_path, vid_path = self.event.screenshot.path, self.event.video.path
        self.assertTrue(os.path.exists(shot_path) and os.path.exists(vid_path))
        self.assertEqual(self.client.get(reverse("delete_event", args=[self.event.pk])).status_code, 405)
        self.assertTrue(Event.objects.filter(pk=self.event.pk).exists())
        res = self.client.post(reverse("delete_event", args=[self.event.pk]))
        self.assertRedirects(res, reverse("events"))
        self.assertFalse(Event.objects.filter(pk=self.event.pk).exists())
        self.assertFalse(os.path.exists(shot_path))
        self.assertFalse(os.path.exists(vid_path))

    def test_deleting_camera_cascades_and_cleans_files(self):
        self.client.force_login(self.alice)
        vid_path = self.event.video.path
        self.client.post(reverse("delete_camera", args=[self.cam.pk]))
        self.assertFalse(Event.objects.exists())
        self.assertFalse(os.path.exists(vid_path))


class EventListTests(TempMediaMixin, TestCase):
    def setUp(self):
        super().setUp()
        self.alice, self.bob = make_user("alice"), make_user("bob")
        self.cam1, self.cam2 = make_camera(self.alice, "One"), make_camera(self.alice, "Two")
        for _ in range(14):
            make_event(self.alice, self.cam1, "weapon")
        make_event(self.alice, self.cam2, "violence")
        make_event(self.bob, make_camera(self.bob), "weapon")
        self.client.force_login(self.alice)

    def test_only_own_events_and_pagination(self):
        res = self.client.get(reverse("events"))
        self.assertEqual(res.context["page"].paginator.count, 15)
        self.assertEqual(len(res.context["page"].object_list), 12)
        res = self.client.get(reverse("events"), {"page": 2})
        self.assertEqual(len(res.context["page"].object_list), 3)

    def test_filters(self):
        res = self.client.get(reverse("events"), {"type": "violence"})
        self.assertEqual(res.context["page"].paginator.count, 1)
        res = self.client.get(reverse("events"), {"camera": self.cam1.pk})
        self.assertEqual(res.context["page"].paginator.count, 14)

    def test_bad_filter_values_do_not_crash(self):
        for params in ({"type": "<script>"}, {"camera": "abc"}, {"date": "not-a-date"}, {"page": "zzz"}):
            self.assertEqual(self.client.get(reverse("events"), params).status_code, 200, params)

    def test_dashboard_counts(self):
        res = self.client.get(reverse("home"))
        self.assertEqual(res.context["total_events"], 15)
        self.assertEqual(res.context["weapon_count"], 14)
        self.assertEqual(res.context["violence_count"], 1)
        self.assertEqual(len(res.context["series"]), 7)
