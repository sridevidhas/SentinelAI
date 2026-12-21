from django.contrib.auth.models import User
from django.db import models

from .validators import validate_camera_source


def screenshot_upload_to(instance, filename):
    return f"screenshots/user_{instance.user_id}/{filename}"


def video_upload_to(instance, filename):
    return f"videos/user_{instance.user_id}/{filename}"


class Camera(models.Model):
    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="cameras")
    name = models.CharField(max_length=100)
    source = models.CharField(
        max_length=255,
        validators=[validate_camera_source],
        help_text="Webcam index (0), an rtsp:// or http(s):// URL, or a file in sample_videos/.",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["name"]
        constraints = [
            models.UniqueConstraint(fields=["user", "name"], name="unique_camera_name_per_user"),
        ]

    def __str__(self):
        return f"{self.name} ({self.source})"


class Event(models.Model):
    WEAPON = "weapon"
    VIOLENCE = "violence"
    EVENT_CHOICES = (
        (WEAPON, "Weapon Detection"),
        (VIOLENCE, "Violence Detection"),
    )

    user = models.ForeignKey(User, on_delete=models.CASCADE, related_name="events")
    camera = models.ForeignKey(
        Camera, on_delete=models.CASCADE, related_name="events", null=True, blank=True
    )
    event_type = models.CharField(max_length=20, choices=EVENT_CHOICES)
    confidence = models.FloatField(null=True, blank=True)
    screenshot = models.ImageField(upload_to=screenshot_upload_to)
    video = models.FileField(upload_to=video_upload_to)
    time = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-time"]
        indexes = [models.Index(fields=["user", "-time"], name="event_user_time_idx")]

    def __str__(self):
        return f"{self.user.username} - {self.event_type} @ {self.time:%Y-%m-%d %H:%M}"
