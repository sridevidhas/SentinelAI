"""Bring the migration history in line with models.py.

* Event.user becomes mandatory (events without an owner would be invisible in
  the UI anyway, so any such legacy rows are removed first).
* Adds ordering, related_names, a (user, -time) index, and a per-user unique
  camera name.
"""
import django.db.models.deletion
from django.conf import settings
from django.db import migrations, models

import detection.models
import detection.validators


def drop_orphan_events(apps, schema_editor):
    Event = apps.get_model("detection", "Event")
    Event.objects.filter(user__isnull=True).delete()


class Migration(migrations.Migration):

    dependencies = [
        ("detection", "0003_event_confidence_event_user_camera_event_camera"),
        migrations.swappable_dependency(settings.AUTH_USER_MODEL),
    ]

    operations = [
        migrations.RunPython(drop_orphan_events, migrations.RunPython.noop),
        migrations.AlterModelOptions(name="camera", options={"ordering": ["name"]}),
        migrations.AlterModelOptions(name="event", options={"ordering": ["-time"]}),
        migrations.AlterField(
            model_name="camera",
            name="source",
            field=models.CharField(
                help_text="Webcam index (0), an rtsp:// or http(s):// URL, or a file in sample_videos/.",
                max_length=255,
                validators=[detection.validators.validate_camera_source],
            ),
        ),
        migrations.AlterField(
            model_name="camera",
            name="user",
            field=models.ForeignKey(
                on_delete=django.db.models.deletion.CASCADE,
                related_name="cameras",
                to=settings.AUTH_USER_MODEL,
            ),
        ),
        migrations.AlterField(
            model_name="event",
            name="camera",
            field=models.ForeignKey(
                blank=True,
                null=True,
                on_delete=django.db.models.deletion.CASCADE,
                related_name="events",
                to="detection.camera",
            ),
        ),
        migrations.AlterField(
            model_name="event",
            name="screenshot",
            field=models.ImageField(upload_to=detection.models.screenshot_upload_to),
        ),
        migrations.AlterField(
            model_name="event",
            name="user",
            field=models.ForeignKey(
                on_delete=django.db.models.deletion.CASCADE,
                related_name="events",
                to=settings.AUTH_USER_MODEL,
            ),
        ),
        migrations.AlterField(
            model_name="event",
            name="video",
            field=models.FileField(upload_to=detection.models.video_upload_to),
        ),
        migrations.AddIndex(
            model_name="event",
            index=models.Index(fields=["user", "-time"], name="event_user_time_idx"),
        ),
        migrations.AddConstraint(
            model_name="camera",
            constraint=models.UniqueConstraint(fields=("user", "name"), name="unique_camera_name_per_user"),
        ),
    ]
