"""HTTP layer. No inference happens here - see services/stream.py."""
import logging
import mimetypes
import os
import re
from datetime import timedelta

from django.contrib import messages
from django.contrib.auth import authenticate, login, logout
from django.contrib.auth.decorators import login_required
from django.core.paginator import Paginator
from django.db.models import Count
from django.db.models.functions import TruncDate
from django.http import FileResponse, Http404, HttpResponse, JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.utils.dateparse import parse_date
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_GET, require_http_methods, require_POST

from . import throttle
from .forms import CameraForm, SignUpForm
from .models import Camera, Event
from .services.stream import stream_manager

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ auth ------
@require_http_methods(["GET", "POST"])
def login_view(request):
    if request.user.is_authenticated:
        return redirect("home")

    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")
        ip = throttle.client_ip(request)

        if throttle.is_locked(username, ip):
            return render(request, "detection/login.html",
                          {"error": "Too many failed attempts. Please try again in a few minutes."},
                          status=429)

        user = authenticate(request, username=username, password=password)
        if user:
            throttle.clear(username, ip)
            login(request, user)
            next_url = request.POST.get("next") or request.GET.get("next")
            if next_url and url_has_allowed_host_and_scheme(
                next_url, allowed_hosts={request.get_host()}, require_https=request.is_secure()
            ):
                return redirect(next_url)
            return redirect("home")

        throttle.register_failure(username, ip)
        return render(request, "detection/login.html", {"error": "Invalid username or password."}, status=401)

    return render(request, "detection/login.html")


@require_http_methods(["GET", "POST"])
def signup_view(request):
    if request.user.is_authenticated:
        return redirect("home")

    form = SignUpForm(request.POST or None)
    if request.method == "POST" and form.is_valid():
        user = form.save()
        Camera.objects.create(user=user, name="Default webcam", source="0")
        messages.success(request, "Account created. Please sign in.")
        return redirect("login")
    return render(request, "detection/signup.html", {"form": form})


@require_POST
def logout_view(request):
    logout(request)
    return redirect("login")


# ----------------------------------------------------------------- pages ------
@login_required
def home(request):
    events = Event.objects.filter(user=request.user)
    counts = {row["event_type"]: row["n"] for row in events.values("event_type").annotate(n=Count("id"))}

    since = timezone.localdate() - timedelta(days=6)
    per_day = {
        row["day"]: row["n"]
        for row in events.filter(time__date__gte=since)
        .annotate(day=TruncDate("time")).values("day").annotate(n=Count("id"))
    }
    days = [since + timedelta(days=i) for i in range(7)]
    series = [{"label": d.strftime("%a"), "count": per_day.get(d, 0)} for d in days]
    peak = max((s["count"] for s in series), default=0) or 1
    for s in series:
        s["height"] = int(s["count"] / peak * 100)

    return render(request, "detection/home.html", {
        "weapon_count": counts.get(Event.WEAPON, 0),
        "violence_count": counts.get(Event.VIOLENCE, 0),
        "total_events": sum(counts.values()),
        "camera_count": Camera.objects.filter(user=request.user).count(),
        "recent": events.select_related("camera")[:5],
        "series": series,
    })


@login_required
def live(request, camera_id=None):
    cameras = list(Camera.objects.filter(user=request.user))
    if not cameras:
        # Accounts created before multi-camera support (or whose cameras were all deleted)
        # get a default webcam so the Live page always works out of the box.
        cameras = [Camera.objects.create(user=request.user, name="Default webcam", source="0")]
        messages.info(request, "No camera was set up, so a default webcam (source 0) was added. "
                               "You can change cameras on the Cameras page.")
    camera = next((c for c in cameras if c.pk == camera_id), None) if camera_id else cameras[0]
    if camera is None:
        raise Http404("Camera not found")
    return render(request, "detection/live.html", {"cameras": cameras, "camera": camera})


@login_required
def events(request):
    qs = Event.objects.filter(user=request.user).select_related("camera")

    event_type = request.GET.get("type", "")
    date = request.GET.get("date", "")
    camera_id = request.GET.get("camera", "")

    if event_type in dict(Event.EVENT_CHOICES):
        qs = qs.filter(event_type=event_type)
    else:
        event_type = ""
    parsed_date = parse_date(date) if date else None     # None for missing *or* malformed input
    if parsed_date:
        qs = qs.filter(time__date=parsed_date)
    else:
        date = ""
    if camera_id.isdigit():
        qs = qs.filter(camera_id=int(camera_id))
    else:
        camera_id = ""

    page = Paginator(qs, 12).get_page(request.GET.get("page"))
    query = request.GET.copy()
    query.pop("page", None)
    return render(request, "detection/events.html", {
        "page": page,
        "cameras": Camera.objects.filter(user=request.user),
        "filters": {"type": event_type, "date": date, "camera": camera_id},
        "querystring": query.urlencode(),
        "choices": Event.EVENT_CHOICES,
    })


@login_required
@require_POST
def delete_event(request, pk):
    event = get_object_or_404(Event, pk=pk, user=request.user)
    event.delete()      # files are removed by the post_delete signal
    messages.success(request, "Event deleted.")
    return redirect("events")


# --------------------------------------------------------------- cameras ------
@login_required
@require_http_methods(["GET", "POST"])
def cameras(request):
    form = CameraForm(request.POST or None, user=request.user)
    if request.method == "POST" and form.is_valid():
        camera = form.save(commit=False)
        camera.user = request.user
        camera.save()
        messages.success(request, f"Camera “{camera.name}” added.")
        return redirect("cameras")
    return render(request, "detection/cameras.html", {
        "form": form,
        "cameras": Camera.objects.filter(user=request.user),
    })


@login_required
@require_POST
def delete_camera(request, pk):
    camera = get_object_or_404(Camera, pk=pk, user=request.user)
    camera.delete()
    messages.success(request, "Camera removed (its recorded events were deleted too).")
    return redirect("cameras")


# ---------------------------------------------------------- live streaming ----
def _mjpeg(stream):
    try:
        seq = -1
        while not stream.stopped:
            item = stream.wait_for_frame(seq, timeout=5.0)
            if item is None:
                # Nothing to send. If the camera is down there is nothing to wait for either:
                # end the response (frees the viewer slot so the stream can shut down). The
                # page keeps polling /status/ and shows the reason.
                if stream.snapshot()["status"] in ("offline", "error"):
                    return
                continue
            seq, jpeg = item
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
    finally:
        stream.remove_viewer()      # runs when the browser disconnects


@login_required
@require_GET
def video_feed(request, camera_id):
    camera = get_object_or_404(Camera, pk=camera_id, user=request.user)
    stream = stream_manager.acquire(camera)
    response = StreamingHttpResponse(_mjpeg(stream), content_type="multipart/x-mixed-replace; boundary=frame")
    response["Cache-Control"] = "no-cache, no-store, must-revalidate"
    return response


@login_required
@require_GET
@never_cache
def camera_status(request, camera_id):
    camera = get_object_or_404(Camera, pk=camera_id, user=request.user)
    stream = stream_manager.peek(camera.pk)
    if stream is None:
        return JsonResponse({"status": "stopped", "error": "", "alert": False, "alert_type": None})
    snap = stream.snapshot()
    snap.pop("viewers", None)
    return JsonResponse(snap)


# ------------------------------------------------- protected media (auth) -----
_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


@login_required
@require_GET
def event_media(request, pk, kind):
    """Serve an event's screenshot/clip only to its owner (supports Range for video seeking)."""
    if kind not in ("screenshot", "video"):
        raise Http404
    event = get_object_or_404(Event, pk=pk, user=request.user)
    field = getattr(event, kind)
    if not field:
        raise Http404
    try:
        path = field.path
        size = os.path.getsize(path)
    except (OSError, ValueError):
        raise Http404("File missing")

    content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
    match = _RANGE_RE.fullmatch(request.headers.get("Range", "").strip())
    if match and kind == "video":
        start_s, end_s = match.groups()
        if start_s == "" and end_s == "":
            match = None
        else:
            if start_s == "":                       # suffix range: last N bytes
                start, end = max(0, size - int(end_s)), size - 1
            else:
                start = int(start_s)
                end = int(end_s) if end_s else size - 1
            end = min(end, size - 1)
            if start > end or start >= size:
                resp = HttpResponse(status=416)
                resp["Content-Range"] = f"bytes */{size}"
                return resp
            with open(path, "rb") as fh:
                fh.seek(start)
                data = fh.read(end - start + 1)
            resp = HttpResponse(data, status=206, content_type=content_type)
            resp["Content-Range"] = f"bytes {start}-{end}/{size}"
            resp["Accept-Ranges"] = "bytes"
            resp["Cache-Control"] = "private, max-age=3600"
            return resp

    resp = FileResponse(open(path, "rb"), content_type=content_type)
    resp["Accept-Ranges"] = "bytes"
    resp["Cache-Control"] = "private, max-age=3600"
    return resp
