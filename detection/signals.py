"""Remove stored files when an Event row goes away (also covers cascades)."""
from django.db.models.signals import post_delete, pre_delete
from django.dispatch import receiver

from .models import Camera, Event


@receiver(post_delete, sender=Event)
def delete_event_files(sender, instance, **kwargs):
    for field in (instance.screenshot, instance.video):
        if field:
            field.delete(save=False)


@receiver(pre_delete, sender=Camera)
def stop_stream_before_camera_delete(sender, instance, **kwargs):
    from .services.stream import stream_manager

    stream_manager.stop(instance.pk)
