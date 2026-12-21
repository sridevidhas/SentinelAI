from django.urls import path

from . import views

urlpatterns = [
    path("", views.login_view, name="login"),
    path("signup/", views.signup_view, name="signup"),
    path("logout/", views.logout_view, name="logout"),

    path("home/", views.home, name="home"),

    path("cameras/", views.cameras, name="cameras"),
    path("cameras/<int:pk>/delete/", views.delete_camera, name="delete_camera"),

    path("live/", views.live, name="live"),
    path("live/<int:camera_id>/", views.live, name="live_camera"),
    path("cameras/<int:camera_id>/feed/", views.video_feed, name="video_feed"),
    path("cameras/<int:camera_id>/status/", views.camera_status, name="camera_status"),

    path("events/", views.events, name="events"),
    path("events/<int:pk>/delete/", views.delete_event, name="delete_event"),
    path("events/<int:pk>/media/<str:kind>/", views.event_media, name="event_media"),
]
