from django.contrib.auth.models import User
from django.core.cache import cache
from django.test import TestCase, override_settings
from django.urls import reverse

from detection.models import Camera

from .helpers import PASSWORD, make_user

GOOD = {"username": "bob", "email": "bob@example.com", "password": PASSWORD, "confirm_password": PASSWORD}


class SignUpTests(TestCase):
    def test_signup_creates_user_and_default_camera(self):
        res = self.client.post(reverse("signup"), GOOD)
        self.assertRedirects(res, reverse("login"))
        user = User.objects.get(username="bob")
        self.assertTrue(user.check_password(PASSWORD))
        self.assertEqual(Camera.objects.filter(user=user).count(), 1)

    def test_password_mismatch_rejected(self):
        res = self.client.post(reverse("signup"), {**GOOD, "confirm_password": "different"})
        self.assertEqual(res.status_code, 200)
        self.assertFalse(User.objects.filter(username="bob").exists())

    def test_weak_passwords_rejected(self):
        for weak in ("12345678", "password", "short1", "bob12345"):
            res = self.client.post(reverse("signup"), {**GOOD, "password": weak, "confirm_password": weak})
            self.assertEqual(res.status_code, 200, weak)
        self.assertFalse(User.objects.filter(username="bob").exists())

    def test_duplicate_username_and_email_rejected(self):
        make_user("bob", "bob@example.com")
        res = self.client.post(reverse("signup"), {**GOOD, "username": "BOB", "email": "other@example.com"})
        self.assertContains(res, "already taken")
        res = self.client.post(reverse("signup"), {**GOOD, "username": "bob2"})
        self.assertContains(res, "already exists")

    def test_invalid_email_rejected(self):
        res = self.client.post(reverse("signup"), {**GOOD, "email": "not-an-email"})
        self.assertEqual(res.status_code, 200)
        self.assertFalse(User.objects.filter(username="bob").exists())


class LoginTests(TestCase):
    def setUp(self):
        cache.clear()
        self.user = make_user("alice")

    def test_login_and_redirect(self):
        res = self.client.post(reverse("login"), {"username": "alice", "password": PASSWORD})
        self.assertRedirects(res, reverse("home"))

    def test_wrong_password(self):
        res = self.client.post(reverse("login"), {"username": "alice", "password": "nope"})
        self.assertEqual(res.status_code, 401)
        self.assertContains(res, "Invalid username or password", status_code=401)

    @override_settings(LOGIN_MAX_ATTEMPTS=3)
    def test_lockout_after_repeated_failures(self):
        for _ in range(3):
            self.client.post(reverse("login"), {"username": "alice", "password": "bad"})
        # even the correct password is refused while locked
        res = self.client.post(reverse("login"), {"username": "alice", "password": PASSWORD})
        self.assertEqual(res.status_code, 429)

    def test_open_redirect_is_blocked(self):
        res = self.client.post(
            reverse("login"), {"username": "alice", "password": PASSWORD, "next": "https://evil.example/"}
        )
        self.assertRedirects(res, reverse("home"))

    def test_logout_requires_post(self):
        self.client.force_login(self.user)
        self.assertEqual(self.client.get(reverse("logout")).status_code, 405)
        res = self.client.post(reverse("logout"))
        self.assertRedirects(res, reverse("login"))
        self.assertEqual(self.client.get(reverse("home")).status_code, 302)


class ProtectedPagesTests(TestCase):
    def test_anonymous_users_are_redirected_to_login(self):
        for name, args in [("home", []), ("live", []), ("events", []), ("cameras", []),
                           ("video_feed", [1]), ("camera_status", [1]),
                           ("event_media", [1, "video"]), ("delete_event", [1])]:
            res = self.client.get(reverse(name, args=args))
            self.assertEqual(res.status_code, 302, name)
            self.assertIn(reverse("login"), res["Location"], name)
