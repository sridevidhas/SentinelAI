from django.contrib import admin

from .models import Camera, Event

admin.site.site_header = "SentinelAI administration"
admin.site.site_title = "SentinelAI admin"
admin.site.index_title = "Manage cameras and events"


@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = ("name", "user", "source", "created_at")
    list_filter = ("user",)
    search_fields = ("name", "source", "user__username")


@admin.register(Event)
class EventAdmin(admin.ModelAdmin):
    list_display = ("id", "user", "camera", "event_type", "confidence", "time")
    list_filter = ("event_type", "user")
    date_hierarchy = "time"
    readonly_fields = ("time",)
