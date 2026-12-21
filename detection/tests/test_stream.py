"""Integration tests of the streaming worker using a synthetic video file
(no webcam, no AI models, no database needed)."""
import threading
import time
from pathlib import Path

import cv2
from django.conf import settings
from django.test import SimpleTestCase, TestCase, TransactionTestCase

from detection.models import Event
from detection.services.detector import Detection, ModelLoadError
from detection.services.stream import CameraStream, EventPayload, StreamManager, save_event_to_db

from .helpers import TempMediaMixin, make_camera, make_user, tiny_jpeg, write_test_video

FAST = {
    **settings.STREAM,
    "TARGET_FPS": 60, "PRE_EVENT_SECONDS": 1, "POST_EVENT_SECONDS": 1, "EVENT_COOLDOWN_SECONDS": 100,
    "ALERT_HOLD_SECONDS": 1, "IDLE_TIMEOUT_SECONDS": 1, "RECONNECT_SECONDS": 0.2, "MAX_FAILED_READS": 5,
}


class ScriptedAnalyzer:
    """Reports a weapon from frame N onwards."""

    def __init__(self, trigger_after=30):
        self.n = 0
        self.trigger_after = trigger_after

    def warm_up(self):
        pass

    def analyze(self, frame):
        self.n += 1
        if self.n > self.trigger_after:
            return Detection(weapon=True, weapon_confidence=0.91, boxes=[(5, 5, 50, 50, 0.91)])
        return Detection()


class StreamWorkerTests(TempMediaMixin, TestCase):
    def setUp(self):
        super().setUp()
        write_test_video(self.samples / "demo.mp4", frames=80)
        self.payloads = []
        self.clip_info = {}

        def sink(payload: EventPayload):
            cap = cv2.VideoCapture(payload.video_path)
            self.clip_info.update(opened=cap.isOpened(), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
            cap.release()
            self.payloads.append(payload)
            Path(payload.video_path).unlink(missing_ok=True)

        self.sink = sink

    def make_stream(self, source="demo.mp4", analyzer=None, **kw):
        return CameraStream(
            camera_id=1, user_id=1, source=source, name="Test cam",
            analyzer_factory=lambda: analyzer or ScriptedAnalyzer(), event_sink=self.sink, config=FAST, **kw,
        )

    def test_detects_records_one_event_and_publishes_frames(self):
        stream = self.make_stream()
        stream.add_viewer()
        stream.start()
        first = stream.wait_for_frame(-1, timeout=10)
        self.assertIsNotNone(first)
        self.assertTrue(first[1].startswith(b"\xff\xd8"))          # a JPEG

        deadline = time.time() + 20
        while not self.payloads and time.time() < deadline:
            stream.wait_for_saves() if stream._pending else time.sleep(0.2)
            time.sleep(0.1)
        snap_during = stream.snapshot()
        stream.remove_viewer()
        stream.stop()
        stream.join(10)
        stream.wait_for_saves()

        self.assertEqual(len(self.payloads), 1, "cooldown must prevent duplicate events")
        p = self.payloads[0]
        self.assertEqual(p.event_type, "weapon")
        self.assertAlmostEqual(p.confidence, 0.91, places=2)
        self.assertTrue(p.screenshot_jpeg.startswith(b"\xff\xd8"))
        self.assertTrue(self.clip_info["opened"])
        self.assertGreater(self.clip_info["frames"], 10)
        self.assertTrue(stream.stopped)
        self.assertIn(snap_during["status"], {"live", "stopped"})

    def test_clip_includes_pre_event_footage(self):
        stream = self.make_stream(analyzer=ScriptedAnalyzer(trigger_after=40))
        stream.add_viewer()
        stream.start()
        deadline = time.time() + 20
        while not self.payloads and time.time() < deadline:
            time.sleep(0.2)
            if stream._pending:
                stream.wait_for_saves()
        stream.stop()
        stream.join(10)
        stream.wait_for_saves()
        self.assertEqual(len(self.payloads), 1)
        # POST_EVENT is 1s at (up to) 60fps. Pre-event footage makes the clip longer than frames-after alone.
        self.assertGreater(self.clip_info["frames"], 20)

    def test_stops_by_itself_after_last_viewer_leaves(self):
        stream = self.make_stream(analyzer=ScriptedAnalyzer(trigger_after=10_000))
        stream.add_viewer()
        stream.start()
        self.assertIsNotNone(stream.wait_for_frame(-1, timeout=10))
        stream.remove_viewer()
        stream.join(10)
        self.assertTrue(stream.stopped)
        self.assertFalse(stream.add_viewer(), "a stopped stream must refuse new viewers")

    def test_unopenable_source_reports_offline_and_stops_on_request(self):
        stream = self.make_stream(source="2")      # no webcam in CI
        stream.add_viewer()
        stream.start()
        deadline = time.time() + 5
        while stream.snapshot()["status"] != "offline" and time.time() < deadline:
            time.sleep(0.1)
        self.assertEqual(stream.snapshot()["status"], "offline")
        stream.stop()
        stream.join(5)
        self.assertTrue(stream.stopped)

    def test_missing_model_surfaces_a_clear_error(self):
        def broken_factory():
            raise ModelLoadError("Weapon model not found: models/best.pt")

        stream = CameraStream(1, 1, "demo.mp4", analyzer_factory=broken_factory,
                              event_sink=self.sink, config=FAST)
        stream.add_viewer()
        stream.start()
        stream.join(5)
        snap = stream.snapshot()
        self.assertEqual(snap["status"], "error")
        self.assertIn("Weapon model not found", snap["error"])


class StreamManagerTests(TempMediaMixin, TestCase):
    def setUp(self):
        super().setUp()
        write_test_video(self.samples / "demo.mp4", frames=40)
        self.manager = StreamManager()
        self.manager.stream_kwargs = {
            "analyzer_factory": lambda: ScriptedAnalyzer(10_000),
            "event_sink": lambda p: None, "config": FAST,
        }
        self.user = make_user("alice")

    def tearDown(self):
        self.manager.stop_all()
        super().tearDown()

    def test_one_stream_per_camera_shared_by_viewers(self):
        cam = make_camera(self.user, "Demo", "demo.mp4")
        s1 = self.manager.acquire(cam)
        s2 = self.manager.acquire(cam)
        self.assertIs(s1, s2)
        self.assertEqual(s1.snapshot()["viewers"], 2)

    def test_different_cameras_have_isolated_streams(self):
        a = make_camera(self.user, "A", "demo.mp4")
        b = make_camera(self.user, "B", "demo.mp4")
        self.assertIsNot(self.manager.acquire(a), self.manager.acquire(b))

    def test_stream_is_replaced_after_it_stopped(self):
        cam = make_camera(self.user, "Demo", "demo.mp4")
        s1 = self.manager.acquire(cam)
        s1.remove_viewer()
        s1.join(10)
        s2 = self.manager.acquire(cam)
        self.assertIsNot(s1, s2)
        self.assertFalse(s2.stopped)

    def test_stop_camera(self):
        cam = make_camera(self.user, "Demo", "demo.mp4")
        s = self.manager.acquire(cam)
        self.manager.stop(cam.pk)
        s.join(10)
        self.assertTrue(s.stopped)
        self.assertIsNone(self.manager.peek(cam.pk))


class SaveEventTests(TempMediaMixin, TestCase):
    def test_save_event_to_db_stores_files_once_and_cleans_temp(self):
        user = make_user("alice")
        cam = make_camera(user)
        tmp_clip = self._tmp / "clip.mp4"
        tmp_clip.write_bytes(b"fakevideo")
        save_event_to_db(EventPayload(user.pk, cam.pk, "violence", 0.77123456, tiny_jpeg(), str(tmp_clip)))

        event = Event.objects.get()
        self.assertEqual((event.user, event.camera, event.event_type), (user, cam, "violence"))
        self.assertEqual(event.confidence, 0.7712)
        self.assertIn(f"user_{user.pk}", event.video.name)
        self.assertEqual(Path(event.video.path).read_bytes(), b"fakevideo")
        self.assertFalse(tmp_clip.exists())
        stored = [p for p in self.media_root.rglob("*") if p.is_file()]
        self.assertEqual(len(stored), 2, "exactly one screenshot and one video, no duplicates")


class VideoFeedViewTests(TempMediaMixin, TestCase):
    """The HTTP generator must release its viewer slot even if the camera is down."""

    def test_feed_ends_and_releases_viewer_when_camera_is_offline(self):
        from detection.services import stream as stream_module

        user = make_user("alice")
        cam = make_camera(user, "Broken", "2")               # no such webcam
        manager = StreamManager()
        manager.stream_kwargs = {"analyzer_factory": lambda: ScriptedAnalyzer(10_000),
                                 "event_sink": lambda p: None, "config": FAST}
        original = stream_module.stream_manager
        stream_module.stream_manager = manager
        import detection.views as views
        views.stream_manager = manager
        try:
            self.client.force_login(user)
            res = self.client.get(f"/cameras/{cam.pk}/feed/")
            body = b"".join(res.streaming_content)         # returns instead of hanging forever
            self.assertEqual(body, b"")
            stream = manager.peek(cam.pk)
            if stream is not None:
                self.assertEqual(stream.snapshot()["viewers"], 0)
                stream.join(10)
                self.assertTrue(stream.stopped)
        finally:
            views.stream_manager = original
            stream_module.stream_manager = original
            manager.stop_all()


class FakeLiveCapture:
    """Stands in for a webcam: delivers 1280x720 frames quickly, like a camera would."""

    def __init__(self):
        import numpy as np
        self.frame = np.zeros((720, 1280, 3), np.uint8)
        self.released = threading.Event()
        self.reads = 0

    def isOpened(self):
        return True

    def read(self):
        time.sleep(0.002)
        self.reads += 1
        return True, self.frame

    def set(self, *args):
        return True

    def release(self):
        self.released.set()


class ShapeRecordingAnalyzer:
    def __init__(self, delay=0.0):
        self.shapes, self.delay = [], delay

    def warm_up(self):
        pass

    def analyze(self, frame):
        self.shapes.append(frame.shape[:2])
        time.sleep(self.delay)
        return Detection()


class LiveCameraStream(CameraStream):
    cap = None

    def _open_capture(self):
        return type(self).cap


class LiveSourceTests(TestCase):
    def setUp(self):
        LiveCameraStream.cap = FakeLiveCapture()
        self.cfg = {**FAST, "MAX_FRAME_WIDTH": 320, "IDLE_TIMEOUT_SECONDS": 0.5}

    def make(self, analyzer):
        return LiveCameraStream(1, 1, "0", analyzer_factory=lambda: analyzer,
                                event_sink=lambda p: None, config=self.cfg)

    def test_frames_are_downscaled_before_analysis_and_fps_is_reported(self):
        analyzer = ShapeRecordingAnalyzer()
        stream = self.make(analyzer)
        stream.add_viewer()
        stream.start()
        self.assertIsNotNone(stream.wait_for_frame(-1, timeout=10))
        time.sleep(0.5)
        snap = stream.snapshot()
        stream.remove_viewer()
        stream.join(10)
        self.assertTrue(stream.stopped)
        self.assertTrue(analyzer.shapes)
        self.assertTrue(all(shape == (180, 320) for shape in analyzer.shapes))
        self.assertGreater(snap["fps"], 0)
        self.assertEqual(snap["status"], "live")

    def test_slow_analysis_skips_frames_instead_of_falling_behind(self):
        analyzer = ShapeRecordingAnalyzer(delay=0.05)           # ~20 analyses/second at best
        stream = self.make(analyzer)
        stream.add_viewer()
        stream.start()
        time.sleep(1.5)
        reads, analysed = LiveCameraStream.cap.reads, len(analyzer.shapes)
        stream.remove_viewer()
        stream.join(10)
        self.assertGreater(reads, analysed * 2, "camera frames must be dropped, not queued")

    def test_device_is_released_only_after_the_reader_thread_stopped(self):
        stream = self.make(ShapeRecordingAnalyzer())
        stream.add_viewer()
        stream.start()
        stream.wait_for_frame(-1, timeout=10)
        stream.remove_viewer()
        stream.join(10)
        self.assertTrue(LiveCameraStream.cap.released.is_set())
        before = LiveCameraStream.cap.reads
        time.sleep(0.2)
        self.assertEqual(LiveCameraStream.cap.reads, before, "grabber must not read after release")

    def test_odd_sized_frames_are_rounded_to_even_dimensions(self):
        import numpy as np
        stream = CameraStream(1, 1, "0", analyzer_factory=lambda: None, config={**FAST, "MAX_FRAME_WIDTH": 641})
        out = stream._shrink(np.zeros((721, 1281, 3), np.uint8))
        self.assertEqual(out.shape[1], 641)
        self.assertEqual(out.shape[0] % 2, 0)


class RecordingStateTests(SimpleTestCase):
    def test_real_fps_is_frames_over_real_seconds(self):
        import numpy as np
        from detection.services.stream import _RecordingState

        class FakeWriter:
            def write(self, frame): pass
            def release(self): pass

        state = _RecordingState(FAST)
        for t in (98.0, 98.5, 99.0, 99.5):                       # pre-event frames (slow camera)
            state.remember(b"jpeg", t)
        state.begin(100.0, Detection(weapon=True, weapon_confidence=0.9),
                    np.zeros((10, 10, 3), np.uint8), b"shot")
        state.attach_writer(FakeWriter(), Path("clip.mp4"), False, nominal_fps=20.0)
        for _ in state.drain_prebuffer():
            state.write(None)
        state.write(None, 100.0)
        for t in (100.5, 101.0, 101.5, 102.0):
            state.write(None, t)
        info = state.finish()
        self.assertEqual(state.clip_start, 98.0)
        self.assertAlmostEqual(info.real_fps, 9 / 4.0)            # 9 frames across 4 real seconds
        self.assertEqual(info.nominal_fps, 20.0)

    def test_finish_without_frames_returns_nothing(self):
        from detection.services.stream import _RecordingState
        self.assertIsNone(_RecordingState(FAST).finish())


class TimedAnalyzer(ShapeRecordingAnalyzer):
    """Slow analyzer that reports a weapon from frame N on and remembers when it ran."""

    def __init__(self, delay=0.15, trigger_after=10):
        super().__init__(delay)
        self.times, self.trigger_after = [], trigger_after

    def analyze(self, frame):
        self.times.append(time.monotonic())
        self.shapes.append(frame.shape[:2])
        time.sleep(self.delay)
        if len(self.times) > self.trigger_after:
            return Detection(weapon=True, weapon_confidence=0.9)
        return Detection()


class ClipDurationTests(TestCase):
    def test_clip_lasts_as_long_as_the_scene_even_when_processing_is_slow(self):
        LiveCameraStream.cap = FakeLiveCapture()
        cfg = {**FAST, "PRE_EVENT_SECONDS": 1, "POST_EVENT_SECONDS": 1.5, "IDLE_TIMEOUT_SECONDS": 0.5,
               "EVENT_COOLDOWN_SECONDS": 100}
        analyzer = TimedAnalyzer(delay=0.15, trigger_after=10)      # ~6 processed frames / second
        results = {}

        def sink(payload):
            cap = cv2.VideoCapture(payload.video_path)
            results["frames"] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            results["fps"] = cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            Path(payload.video_path).unlink(missing_ok=True)

        stream = LiveCameraStream(1, 1, "0", analyzer_factory=lambda: analyzer, event_sink=sink, config=cfg)
        stream.add_viewer()
        stream.start()
        deadline = time.time() + 25
        while "frames" not in results and time.time() < deadline:
            time.sleep(0.2)
            if stream._pending:
                stream.wait_for_saves()
        stream.remove_viewer()
        stream.join(10)
        stream.wait_for_saves()

        self.assertIn("frames", results, "an event clip should have been produced")
        duration = results["frames"] / results["fps"]
        # The clip's frames are the last F processed frames; their real time span is the truth.
        end = next(i for i, t in enumerate(analyzer.times)
                   if t - analyzer.times[analyzer.trigger_after] >= cfg["POST_EVENT_SECONDS"])
        start = max(0, end - results["frames"] + 1)
        real_span = analyzer.times[end] - analyzer.times[start]
        self.assertAlmostEqual(duration, real_span, delta=0.6,
                               msg=f"clip plays {duration:.1f}s but covered {real_span:.1f}s of real time")
        self.assertGreater(duration, 1.5)


class ScoreDisplayTests(TestCase):
    def _stream(self, **cfg):
        return CameraStream(1, 1, "0", analyzer_factory=lambda: None, config={**FAST, **cfg})

    def test_overlay_is_drawn_only_when_enabled_and_violence_model_present(self):
        import numpy as np
        frame = np.zeros((120, 400, 3), np.uint8)
        det = Detection(violence_enabled=True, violence_ready=True, violence_confidence=0.37)
        with_overlay = self._stream(SHOW_SCORES=True)._annotate(frame, det)
        without = self._stream(SHOW_SCORES=False)._annotate(frame, det)
        no_model = self._stream(SHOW_SCORES=True)._annotate(frame, Detection())
        top_right = lambda img: img[:30, 200:]
        self.assertGreater(int(top_right(with_overlay).sum()), 0)
        self.assertEqual(int(top_right(without).sum()), 0)
        self.assertEqual(int(top_right(no_model).sum()), 0)

    def test_status_reports_score_only_after_first_prediction(self):
        stream = self._stream()
        self.assertIsNone(stream.snapshot()["violence_score"])
        state = __import__("detection.services.stream", fromlist=["_RecordingState"])._RecordingState(FAST)
        import numpy as np
        stream._process(np.zeros((60, 80, 3), np.uint8),
                        type("A", (), {"analyze": lambda self, f: Detection(
                            violence_enabled=True, violence_ready=True, violence_confidence=0.4567)})(),
                        state)
        self.assertEqual(stream.snapshot()["violence_score"], 0.46)


class BimodalAnalyzer(TimedAnalyzer):
    """Frame times alternate fast / slow, like YOLO running on every 2nd frame."""

    def analyze(self, frame):
        self.times.append(time.monotonic())
        self.shapes.append(frame.shape[:2])
        time.sleep(0.2 if len(self.times) % 2 == 0 else 0.004)
        if len(self.times) > self.trigger_after:
            return Detection(weapon=True, weapon_confidence=0.9)
        return Detection()


class PreEventLengthTests(TestCase):
    def test_clip_never_exceeds_pre_plus_post_seconds(self):
        LiveCameraStream.cap = FakeLiveCapture()
        cfg = {**FAST, "PRE_EVENT_SECONDS": 1, "POST_EVENT_SECONDS": 1.5, "IDLE_TIMEOUT_SECONDS": 0.5,
               "EVENT_COOLDOWN_SECONDS": 100}
        analyzer = BimodalAnalyzer(trigger_after=60)         # long quiet phase fills the pre-buffer
        results = {}

        def sink(payload):
            cap = cv2.VideoCapture(payload.video_path)
            results["duration"] = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
            cap.release()
            Path(payload.video_path).unlink(missing_ok=True)

        stream = LiveCameraStream(1, 1, "0", analyzer_factory=lambda: analyzer, event_sink=sink, config=cfg)
        stream.add_viewer()
        stream.start()
        deadline = time.time() + 40
        while "duration" not in results and time.time() < deadline:
            time.sleep(0.2)
            if stream._pending:
                stream.wait_for_saves()
        stream.remove_viewer()
        stream.join(10)
        stream.wait_for_saves()
        self.assertIn("duration", results)
        limit = cfg["PRE_EVENT_SECONDS"] + cfg["POST_EVENT_SECONDS"] + 1.0
        self.assertLessEqual(results["duration"], limit,
                             f"clip is {results['duration']:.1f}s but should be about "
                             f"{cfg['PRE_EVENT_SECONDS'] + cfg['POST_EVENT_SECONDS']:.1f}s")


class RecordingStateTimingTests(SimpleTestCase):
    def test_fps_estimate_is_not_inflated_by_alternating_fast_and_slow_frames(self):
        from detection.services.stream import _RecordingState
        state = _RecordingState(FAST)
        t = 0.0
        for i in range(200):
            t += 0.01 if i % 2 else 0.3           # true throughput: 2 frames per 0.31 s = 6.5 fps
            state.tick(t)
        self.assertLess(state.fps, 10)
        self.assertGreater(state.fps, 4)

    def test_prebuffer_is_trimmed_by_age_not_by_frame_count(self):
        from detection.services.stream import _RecordingState
        state = _RecordingState({**FAST, "PRE_EVENT_SECONDS": 3})
        for i in range(100):                      # one frame every 0.1 s for 10 s
            state.remember(b"j", i * 0.1)
        state.tick(9.9)
        ages = [9.9 - t for t, _ in state._prebuffer]
        self.assertTrue(all(age <= 3.0 + 1e-9 for age in ages))
        self.assertGreaterEqual(len(state._prebuffer), 25)
