"""Per-camera streaming workers.

Design
------
* One ``CameraStream`` (a daemon thread) per camera. It owns *all* of that
  camera's mutable state (frame buffers, smoothing, recording, alert flag), so
  nothing is shared between cameras or users.
* The HTTP layer never runs inference. It only reads the latest annotated JPEG
  that the worker publishes, so a slow model cannot block web workers and many
  viewers can watch one camera without opening it twice.
* A stream starts when the first viewer arrives and stops by itself shortly
  after the last viewer leaves (and never while a clip is being recorded).
* Clips contain ``PRE_EVENT_SECONDS`` of footage *before* the trigger plus
  ``POST_EVENT_SECONDS`` after it. They are written straight to disk, not held
  in RAM, and encoded/saved on a background pool so the live view never stalls.
* Saving an event is injected (``event_sink``) which keeps the stream logic
  testable without a database.
"""
import logging
import os
import tempfile
import threading
import time
import uuid
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings
from django.core.files import File
from django.core.files.base import ContentFile

from ..validators import is_file_source, resolve_camera_source
from .detector import Detection, ModelLoadError, default_analyzer_factory
from .media_tools import needs_retiming, transcode_to_h264

logger = logging.getLogger("detection.stream")

_save_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="event-save")


@dataclass
class EventPayload:
    user_id: int
    camera_id: int
    event_type: str
    confidence: float
    screenshot_jpeg: bytes
    video_path: str          # temp file; the sink must consume/delete it


def save_event_to_db(payload: EventPayload) -> None:
    """Default sink: persist the event with its screenshot + clip, then drop the temp clip."""
    from django.db import close_old_connections

    from ..models import Event

    try:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        base = f"cam{payload.camera_id}_{stamp}_{uuid.uuid4().hex[:8]}"
        event = Event(
            user_id=payload.user_id,
            camera_id=payload.camera_id,
            event_type=payload.event_type,
            confidence=round(payload.confidence, 4),
        )
        event.screenshot.save(f"{base}.jpg", ContentFile(payload.screenshot_jpeg), save=False)
        with open(payload.video_path, "rb") as fh:
            event.video.save(f"{base}.mp4", File(fh), save=False)
        event.save()
        logger.info("Saved %s event #%s for camera %s", payload.event_type, event.pk, payload.camera_id)
    finally:
        Path(payload.video_path).unlink(missing_ok=True)
        close_old_connections()


class _FrameGrabber(threading.Thread):
    """Continuously reads a live camera and keeps only the NEWEST frame.

    Webcams and RTSP cameras queue frames while the AI models are busy. Processing
    that backlog one frame at a time makes the picture lag further and further
    behind real time. The grabber always overwrites the previous frame, so the
    worker simply skips frames it had no time for and stays "live".
    """

    def __init__(self, cap):
        super().__init__(name="frame-grabber", daemon=True)
        self._cap = cap
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self.failed = 0
        self._halt = threading.Event()

    def run(self):
        while not self._halt.is_set():
            ok, frame = self._cap.read()
            with self._cond:
                if ok:
                    self._frame, self._seq, self.failed = frame, self._seq + 1, 0
                else:
                    self.failed += 1
                self._cond.notify_all()
            if not ok:
                time.sleep(0.05)

    def get(self, last_seq, timeout=1.0):
        """Return (seq, frame) newer than last_seq, or None if none arrived in time."""
        with self._cond:
            self._cond.wait_for(lambda: self._seq != last_seq or self._halt.is_set(), timeout)
            if self._frame is None or self._seq == last_seq:
                return None
            return self._seq, self._frame

    def shutdown(self):
        self._halt.set()
        with self._cond:
            self._cond.notify_all()
        self.join(timeout=5)


class CameraStream:
    def __init__(self, camera_id, user_id, source, name="", analyzer_factory=None,
                 event_sink=None, config=None, on_exit=None):
        self.camera_id = camera_id
        self.user_id = user_id
        self.source = source
        self.name = name or f"Camera {camera_id}"
        self.cfg = config or settings.STREAM
        self._analyzer_factory = analyzer_factory or default_analyzer_factory
        self._event_sink = event_sink or save_event_to_db
        self._on_exit = on_exit

        # shared state (guarded by _cond)
        self._cond = threading.Condition()
        self._latest_jpeg: bytes | None = None
        self._seq = 0
        self._viewers = 0
        self._last_viewer_at = time.monotonic()
        self._stopping = False
        self._stopped = False
        self._alert_until = 0.0
        self._alert_type: str | None = None
        self._status = "starting"
        self._error = ""
        self._fps = 0.0
        self._violence_score = None      # None until the violence model has produced a value

        self._thread = threading.Thread(target=self._run, name=f"camera-{camera_id}", daemon=True)
        self._pending = []   # futures of in-flight event saves

    # ------------------------------------------------------------------ public
    def start(self):
        self._thread.start()

    def stop(self):
        with self._cond:
            self._stopping = True
            self._cond.notify_all()

    def join(self, timeout=None):
        self._thread.join(timeout)

    def wait_for_saves(self, timeout=30.0):
        for fut in list(self._pending):
            fut.result(timeout=timeout)

    @property
    def stopped(self) -> bool:
        return self._stopped

    def add_viewer(self) -> bool:
        """Register a viewer. Returns False if the stream is shutting down."""
        with self._cond:
            if self._stopping or self._stopped:
                return False
            self._viewers += 1
            self._last_viewer_at = time.monotonic()
            return True

    def remove_viewer(self):
        with self._cond:
            self._viewers = max(0, self._viewers - 1)
            self._last_viewer_at = time.monotonic()

    def wait_for_frame(self, last_seq, timeout=5.0):
        """Block until a frame newer than last_seq exists. Returns (seq, jpeg) or None."""
        with self._cond:
            self._cond.wait_for(
                lambda: (self._latest_jpeg is not None and self._seq != last_seq) or self._stopped or self._stopping,
                timeout,
            )
            if self._latest_jpeg is None or self._seq == last_seq:
                return None
            return self._seq, self._latest_jpeg

    def snapshot(self) -> dict:
        with self._cond:
            alert = time.monotonic() < self._alert_until
            return {
                "status": self._status,
                "error": self._error,
                "alert": alert,
                "alert_type": self._alert_type if alert else None,
                "viewers": self._viewers,
                "fps": round(self._fps, 1),
                "violence_score": None if self._violence_score is None else round(self._violence_score, 2),
            }

    # ----------------------------------------------------------------- internals
    def _set_status(self, status, error=""):
        with self._cond:
            self._status = status
            self._error = error

    def _publish(self, jpeg: bytes):
        with self._cond:
            self._latest_jpeg = jpeg
            self._seq += 1
            self._cond.notify_all()

    def _should_idle_stop(self, recording: bool) -> bool:
        with self._cond:
            if self._stopping:
                return not recording
            if recording or self._viewers > 0:
                return False
            if time.monotonic() - self._last_viewer_at > self.cfg["IDLE_TIMEOUT_SECONDS"]:
                self._stopping = True   # new viewers are refused from now on
                return True
            return False

    def _open_capture(self):
        target = resolve_camera_source(str(self.source))
        cap = cv2.VideoCapture(target)
        if not cap.isOpened():
            return None
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # best effort: ask the driver not to queue frames
        except Exception:  # noqa: BLE001
            pass
        return cap

    def _run(self):
        analyzer = None
        state = None
        try:
            self._set_status("loading")
            analyzer = self._analyzer_factory()
            analyzer.warm_up()
            state = _RecordingState(self.cfg)
            file_source = is_file_source(str(self.source))
            frame_interval = 1.0 / self.cfg["TARGET_FPS"]

            while not self._should_idle_stop(state.recording):
                cap = self._open_capture()
                if cap is None:
                    self._set_status("offline", "Cannot open camera source.")
                    logger.warning("Camera %s: cannot open source %r", self.camera_id, self.source)
                    if self._sleep_unless_stopping(self.cfg["RECONNECT_SECONDS"]):
                        break
                    continue

                self._set_status("live")
                grabber = None if file_source else _FrameGrabber(cap)
                if grabber:
                    grabber.start()
                try:
                    if file_source:
                        self._read_file_loop(cap, analyzer, state, frame_interval)
                    else:
                        self._read_live_loop(grabber, analyzer, state)
                finally:
                    if grabber:
                        grabber.shutdown()     # stop the reader before releasing the device
                    cap.release()

                if state.recording:       # connection dropped mid-clip: save what we have
                    self._finish_clip(state)
                if self._stopping:
                    break
                if self._sleep_unless_stopping(self.cfg["RECONNECT_SECONDS"]):
                    break
        except ModelLoadError as exc:
            logger.error("Camera %s: %s", self.camera_id, exc)
            self._set_status("error", str(exc))
        except Exception as exc:  # noqa: BLE001 - last-resort guard for the worker thread
            logger.exception("Camera %s: stream crashed", self.camera_id)
            self._set_status("error", f"Stream crashed: {exc}")
        finally:
            if state is not None and state.recording:
                self._finish_clip(state)
            close = getattr(analyzer, "close", None)
            if close:
                close()
            with self._cond:
                self._stopped = True
                if self._status not in ("error",):
                    self._status = "stopped"
                self._cond.notify_all()
            if self._on_exit:
                self._on_exit(self)

    def _read_live_loop(self, grabber, analyzer, state):
        """Webcam / network camera: always process the newest frame, skipping any backlog."""
        last_seq = 0
        while not self._should_idle_stop(state.recording):
            item = grabber.get(last_seq, timeout=1.0)
            if item is None:
                if grabber.failed >= self.cfg["MAX_FAILED_READS"]:
                    logger.warning("Camera %s: too many failed reads, reconnecting", self.camera_id)
                    self._set_status("offline", "Lost connection, retrying...")
                    return
                continue
            last_seq, frame = item
            if self._status != "live":
                self._set_status("live")
            self._process(frame, analyzer, state)

    def _read_file_loop(self, cap, analyzer, state, frame_interval):
        """Demo video file: read in order at a fixed pace and loop at the end."""
        failed = 0
        while not self._should_idle_stop(state.recording):
            started = time.monotonic()
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                failed += 1
                if failed >= self.cfg["MAX_FAILED_READS"]:
                    logger.warning("Camera %s: too many failed reads, reconnecting", self.camera_id)
                    self._set_status("offline", "Lost connection, retrying...")
                    return
                time.sleep(0.05)
                continue
            failed = 0
            self._process(frame, analyzer, state)
            time.sleep(max(0.0, frame_interval - (time.monotonic() - started)))

    def _sleep_unless_stopping(self, seconds) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self._should_idle_stop(False):
                return True
            time.sleep(0.1)
        return False

    # ------------------------------------------------------------- frame handling
    def _shrink(self, frame):
        """Downscale big frames (e.g. 1080p webcams): far less AI + encoding work per frame."""
        limit = self.cfg.get("MAX_FRAME_WIDTH", 0)
        h, w = frame.shape[:2]
        if limit and w > limit:
            new_h = max(2, int(h * limit / w) // 2 * 2)          # even sizes keep H.264 happy
            return cv2.resize(frame, (limit, new_h), interpolation=cv2.INTER_AREA)
        return frame

    def _process(self, frame, analyzer, state):
        now = time.monotonic()
        frame = self._shrink(frame)
        detection = analyzer.analyze(frame)
        annotated = self._annotate(frame, detection)

        state.tick(now)
        with self._cond:
            self._fps = state.fps
            self._violence_score = detection.violence_confidence if detection.violence_ready else None

        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, self.cfg["JPEG_QUALITY"]])
        if not ok:
            return
        jpeg = buf.tobytes()
        self._publish(jpeg)

        if detection.threat:
            with self._cond:
                self._alert_until = now + self.cfg["ALERT_HOLD_SECONDS"]
                self._alert_type = detection.event_type

        if state.recording:
            state.write(annotated, now)
            if detection.event_type == state.event_type:
                state.peak = max(state.peak, detection.confidence)
            if now - state.started_at >= self.cfg["POST_EVENT_SECONDS"]:
                self._finish_clip(state)
        elif detection.threat and now - state.last_event_at > self.cfg["EVENT_COOLDOWN_SECONDS"]:
            state.begin(now, detection, annotated, jpeg)
            self._seed_clip(state)
        else:
            state.remember(jpeg, now)

    def _seed_clip(self, state):
        """Open the writer and flush the pre-event buffer into it."""
        h, w = state.frame_size
        path = Path(tempfile.gettempdir()) / f"cctv_clip_{uuid.uuid4().hex}.mp4"
        writer, h264 = _open_writer(path, state.fps, (w, h))
        state.attach_writer(writer, path, h264, nominal_fps=state.fps)
        for old in state.drain_prebuffer():
            frame = cv2.imdecode(np.frombuffer(old, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None:
                state.write(frame)
        state.write(state.first_frame, state.started_at)

    def _finish_clip(self, state):
        info = state.finish()
        if info is None:
            return

        def work():
            path = info.path
            try:
                # Convert when the browser can't play the codec, or when the clip's speed is off.
                if not info.h264 or needs_retiming(info.nominal_fps, info.real_fps):
                    path = transcode_to_h264(path, nominal_fps=info.nominal_fps, real_fps=info.real_fps)
                self._event_sink(EventPayload(
                    user_id=self.user_id, camera_id=self.camera_id, event_type=info.event_type,
                    confidence=info.confidence, screenshot_jpeg=info.screenshot_jpeg, video_path=str(path),
                ))
            except Exception:  # noqa: BLE001
                logger.exception("Camera %s: failed to save event", self.camera_id)
                Path(path).unlink(missing_ok=True)
                Path(info.path).unlink(missing_ok=True)

        self._pending = [f for f in self._pending if not f.done()]
        self._pending.append(_save_pool.submit(work))

    def _annotate(self, frame, detection: Detection):
        out = frame.copy()
        red = (0, 0, 255)
        for x1, y1, x2, y2, conf in detection.boxes:
            cv2.rectangle(out, (x1, y1), (x2, y2), red, 2)
            cv2.putText(out, f"weapon {conf:.2f}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, red, 2)
        if self.cfg.get("SHOW_SCORES"):
            yellow = (0, 220, 255)
            for x1, y1, x2, y2, conf in detection.weak_boxes:
                cv2.rectangle(out, (x1, y1), (x2, y2), yellow, 1)
                cv2.putText(out, f"weak {conf:.2f}", (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, yellow, 1)
        y = 40
        if detection.weapon:
            cv2.putText(out, "WEAPON DETECTED", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1, red, 2)
            y += 40
        if detection.violence:
            cv2.putText(out, "VIOLENCE DETECTED", (20, y), cv2.FONT_HERSHEY_SIMPLEX, 1, red, 2)
        if self.cfg.get("SHOW_SCORES") and detection.violence_enabled:
            if detection.violence_ready:
                above = detection.violence_confidence > settings.DETECTION["VIOLENCE_THRESHOLD"]
                text, colour = f"violence {detection.violence_confidence:.2f}", ((0, 140, 255) if above else (80, 220, 80))
                if detection.people >= 0:
                    text += f" | people {detection.people}"
            else:
                text, colour = "violence: warming up", (200, 200, 200)
            size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
            cv2.putText(out, text, (max(5, out.shape[1] - size - 10), 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1, cv2.LINE_AA)
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(out, f"{self.name}  {stamp}", (10, out.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        return out


def _open_writer(path: Path, fps: float, size):
    """Prefer H.264 (plays in browsers). Fall back to mp4v; we transcode later if needed."""
    for code, is_h264 in (("avc1", True), ("mp4v", False)):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*code), fps, size)
        if writer.isOpened():
            return writer, is_h264
        writer.release()
    raise RuntimeError("No usable video codec available in OpenCV.")


@dataclass
class _ClipInfo:
    event_type: str
    confidence: float
    screenshot_jpeg: bytes
    path: Path
    h264: bool
    nominal_fps: float     # fps the writer was told
    real_fps: float        # frames actually written / real seconds they covered


class _RecordingState:
    """Mutable recording bookkeeping for one stream (touched only by its own thread)."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.recording = False
        self.last_event_at = -1e9
        self.fps = float(cfg["TARGET_FPS"])
        self._last_tick = None
        self._dt_avg = None                # moving average of seconds between processed frames
        self._prebuffer = deque()          # (monotonic time, jpeg)
        self.writer = None
        self.path = None
        self.h264 = False
        self.nominal_fps = self.fps
        self.event_type = None
        self.peak = 0.0
        self.started_at = 0.0
        self.clip_start = 0.0              # wall time of the first frame in the clip
        self._last_write = 0.0
        self.screenshot_jpeg = b""
        self.first_frame = None
        self.frame_size = (0, 0)
        self._frames_written = 0

    def tick(self, now):
        """Update the real processing speed and drop pre-event frames that are too old.

        Speed is 1 / (moving average of the time between frames). Averaging the *instant* fps
        instead would be badly biased when frame times alternate fast/slow (e.g. the weapon
        model running on every 2nd frame): it would report 5x the true speed.
        """
        if self._last_tick is not None:
            dt = now - self._last_tick
            if dt > 0:
                self._dt_avg = dt if self._dt_avg is None else 0.9 * self._dt_avg + 0.1 * dt
                self.fps = min(60.0, max(1.0, 1.0 / self._dt_avg))
        self._last_tick = now
        cutoff = now - self.cfg["PRE_EVENT_SECONDS"]
        while self._prebuffer and self._prebuffer[0][0] < cutoff:   # trim by AGE, not frame count
            self._prebuffer.popleft()

    def remember(self, jpeg, now):
        self._prebuffer.append((now, jpeg))

    def drain_prebuffer(self):
        items = list(self._prebuffer)
        self._prebuffer.clear()
        if items:
            self.clip_start = items[0][0]
        return [jpeg for _, jpeg in items]

    def begin(self, now, detection, annotated, jpeg):
        self.recording = True
        self.started_at = now
        self.clip_start = now
        self._last_write = now
        self.last_event_at = now
        self.event_type = detection.event_type
        self.peak = detection.confidence
        self.screenshot_jpeg = jpeg
        self.first_frame = annotated
        self.frame_size = annotated.shape[:2]
        self._frames_written = 0

    def attach_writer(self, writer, path, h264, nominal_fps):
        self.writer, self.path, self.h264, self.nominal_fps = writer, path, h264, nominal_fps

    def write(self, frame, now=None):
        if self.writer is not None:
            self.writer.write(frame)
            self._frames_written += 1
            if now is not None:
                self._last_write = now

    def finish(self):
        if not self.recording:
            return None
        self.recording = False
        if self.writer is not None:
            self.writer.release()
        info = None
        if self._frames_written > 0 and self.path is not None:
            seconds = max(0.001, self._last_write - self.clip_start)
            real_fps = min(60.0, max(1.0, self._frames_written / seconds))
            info = _ClipInfo(self.event_type, self.peak, self.screenshot_jpeg, self.path,
                             self.h264, self.nominal_fps, real_fps)
        self.writer = None
        self.first_frame = None
        return info


class StreamManager:
    """Process-wide registry of running camera streams."""

    def __init__(self, stream_cls=CameraStream):
        self._stream_cls = stream_cls
        self._lock = threading.Lock()
        self._streams: dict[int, CameraStream] = {}
        self.stream_kwargs: dict = {}

    def acquire(self, camera) -> CameraStream:
        """Get (or start) the stream for ``camera`` and register one viewer on it."""
        with self._lock:
            stream = self._streams.get(camera.pk)
            if stream is not None and (stream.stopped or stream.source != camera.source):
                stream.stop()
                self._streams.pop(camera.pk, None)
                stream = None
            if stream is None or not stream.add_viewer():
                stream = self._stream_cls(
                    camera_id=camera.pk, user_id=camera.user_id, source=camera.source,
                    name=camera.name, on_exit=self._forget, **self.stream_kwargs,
                )
                stream.add_viewer()
                self._streams[camera.pk] = stream
                stream.start()
            return stream

    def peek(self, camera_id):
        with self._lock:
            return self._streams.get(camera_id)

    def stop(self, camera_id):
        with self._lock:
            stream = self._streams.pop(camera_id, None)
        if stream:
            stream.stop()

    def stop_all(self):
        with self._lock:
            streams, self._streams = list(self._streams.values()), {}
        for stream in streams:
            stream.stop()
        for stream in streams:
            stream.join(timeout=10)

    def _forget(self, stream):
        with self._lock:
            if self._streams.get(stream.camera_id) is stream:
                del self._streams[stream.camera_id]


stream_manager = StreamManager()
