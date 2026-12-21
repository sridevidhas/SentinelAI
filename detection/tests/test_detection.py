import numpy as np
from django.test import SimpleTestCase

from detection.services.detector import Detection, FrameAnalyzer
from detection.services.smoothing import HitWindow


class HitWindowTests(SimpleTestCase):
    def test_single_noisy_frame_does_not_trigger(self):
        w = HitWindow(window=5, min_hits=3)
        self.assertFalse(w.update(True))
        self.assertFalse(w.update(False))
        self.assertFalse(w.update(True))

    def test_triggers_when_persistent_and_clears_after(self):
        w = HitWindow(window=5, min_hits=3)
        states = [w.update(x) for x in (True, True, True)]
        self.assertEqual(states, [False, False, True])
        for _ in range(5):
            w.update(False)
        self.assertFalse(w.active)

    def test_invalid_config(self):
        with self.assertRaises(ValueError):
            HitWindow(window=0)
        with self.assertRaises(ValueError):
            HitWindow(window=3, min_hits=4)


class FakeRegistry:
    def __init__(self, weapon_boxes=None, violence_scores=None):
        self.weapon_boxes = weapon_boxes or []
        self.violence_scores = list(violence_scores or [])
        self.weapon_calls = 0
        self.violence_calls = 0
        self.last_batch_shape = None

    def detect_weapons(self, frame, conf):
        self.weapon_calls += 1
        return list(self.weapon_boxes)

    def predict_violence(self, batch):
        self.violence_calls += 1
        self.last_batch_shape = batch.shape
        return self.violence_scores.pop(0) if self.violence_scores else 0.0


CFG = {
    "WEAPON_CONF_THRESHOLD": 0.5, "VIOLENCE_THRESHOLD": 0.5, "VIOLENCE_IMG_SIZE": 96,
    "VIOLENCE_SEQUENCE_LENGTH": 10, "VIOLENCE_STRIDE": 2, "VIOLENCE_BGR_TO_RGB": False,
    "SMOOTHING_WINDOW": 3, "SMOOTHING_MIN_HITS": 2,
}
FRAME = np.zeros((120, 160, 3), np.uint8)


class FrameAnalyzerTests(SimpleTestCase):
    def test_weapon_needs_persistence(self):
        reg = FakeRegistry(weapon_boxes=[(1, 2, 30, 40, 0.8)])
        a = FrameAnalyzer(reg, CFG)
        first = a.analyze(FRAME)
        second = a.analyze(FRAME)
        self.assertFalse(first.weapon)          # 1 of 2 required hits
        self.assertTrue(second.weapon)
        self.assertEqual(second.event_type, "weapon")
        self.assertAlmostEqual(second.confidence, 0.8)
        self.assertEqual(len(second.boxes), 1)

    def test_no_weapon_no_alert(self):
        a = FrameAnalyzer(FakeRegistry(), CFG)
        for _ in range(10):
            self.assertFalse(a.analyze(FRAME).threat)

    def test_violence_waits_for_full_sequence_and_respects_stride(self):
        reg = FakeRegistry(violence_scores=[0.9] * 10)
        a = FrameAnalyzer(reg, CFG)
        results = [a.analyze(FRAME) for _ in range(9)]
        self.assertEqual(reg.violence_calls, 0)             # buffer (10) not full yet
        self.assertFalse(any(r.violence for r in results))
        a.analyze(FRAME)                                      # frame 10 -> evaluated (10 % 2 == 0)
        self.assertEqual(reg.violence_calls, 1)
        self.assertEqual(reg.last_batch_shape, (1, 10, 96, 96, 3))
        a.analyze(FRAME)                                      # frame 11 -> skipped by stride
        self.assertEqual(reg.violence_calls, 1)
        r = a.analyze(FRAME)                                  # frame 12 -> 2nd hit -> active
        self.assertEqual(reg.violence_calls, 2)
        self.assertTrue(r.violence)
        self.assertEqual(r.event_type, "violence")

    def test_weapon_has_priority_in_event_type(self):
        d = Detection(weapon=True, weapon_confidence=0.7, violence=True, violence_confidence=0.9)
        self.assertEqual(d.event_type, "weapon")
        self.assertEqual(d.confidence, 0.7)

    def test_analyzers_do_not_share_state(self):
        a = FrameAnalyzer(FakeRegistry(weapon_boxes=[(0, 0, 5, 5, 0.9)]), CFG)
        b = FrameAnalyzer(FakeRegistry(), CFG)
        for _ in range(3):
            a.analyze(FRAME)
        self.assertFalse(b.analyze(FRAME).threat)


class SlowViolenceRegistry(FakeRegistry):
    """Violence prediction takes a long time, like a real CNN-LSTM on a CPU."""

    def __init__(self, delay=0.6, score=0.9):
        super().__init__()
        self.delay, self.score = delay, score

    def predict_violence(self, batch):
        import time
        self.violence_calls += 1
        time.sleep(self.delay)
        return self.score


class PerformanceBehaviourTests(SimpleTestCase):
    def test_weapon_model_runs_only_every_nth_frame_and_boxes_are_reused(self):
        reg = FakeRegistry(weapon_boxes=[(1, 2, 30, 40, 0.8)])
        a = FrameAnalyzer(reg, {**CFG, "WEAPON_STRIDE": 3})
        results = [a.analyze(FRAME) for _ in range(9)]
        self.assertEqual(reg.weapon_calls, 3)                       # frames 1, 4, 7
        self.assertTrue(all(len(r.boxes) == 1 for r in results))   # boxes persist between runs

    def test_smoothing_counts_evaluated_frames_not_skipped_ones(self):
        reg = FakeRegistry(weapon_boxes=[(0, 0, 9, 9, 0.9)])
        a = FrameAnalyzer(reg, {**CFG, "WEAPON_STRIDE": 2})         # needs 2 hits
        states = [a.analyze(FRAME).weapon for _ in range(4)]
        self.assertEqual(states, [False, False, True, True])        # 2nd evaluation = frame 3

    def test_violence_prediction_does_not_block_the_video(self):
        import time
        reg = SlowViolenceRegistry(delay=0.6)
        a = FrameAnalyzer(reg, {**CFG, "VIOLENCE_ASYNC": True, "VIOLENCE_STRIDE": 1})
        try:
            for _ in range(9):
                a.analyze(FRAME)
            started = time.monotonic()
            a.analyze(FRAME)                                          # buffer full -> prediction starts
            for _ in range(5):
                a.analyze(FRAME)                                      # prediction still running
            elapsed = time.monotonic() - started
            self.assertLess(elapsed, 0.3, "analyze() must not wait for the slow violence model")
            self.assertEqual(reg.violence_calls, 1, "no new prediction while one is running")
            a.wait_idle()
            result = a.analyze(FRAME)
            self.assertAlmostEqual(result.violence_confidence, 0.9)   # result arrives later
        finally:
            a.close()

    def test_async_errors_are_logged_not_raised(self):
        class Broken(FakeRegistry):
            def predict_violence(self, batch):
                raise RuntimeError("boom")

        a = FrameAnalyzer(Broken(), {**CFG, "VIOLENCE_ASYNC": True, "VIOLENCE_STRIDE": 1})
        try:
            with self.assertLogs("detection.detector", level="ERROR"):
                for _ in range(10):
                    a.analyze(FRAME)
                try:
                    a.wait_idle()
                except RuntimeError:
                    pass
                import time
                time.sleep(0.2)
        finally:
            a.close()


class ViolenceTuningTests(SimpleTestCase):
    def test_violence_uses_its_own_smoothing_settings(self):
        cfg = {**CFG, "SMOOTHING_WINDOW": 5, "SMOOTHING_MIN_HITS": 3,
               "VIOLENCE_SMOOTHING_WINDOW": 2, "VIOLENCE_SMOOTHING_MIN_HITS": 1, "VIOLENCE_STRIDE": 1,
               "VIOLENCE_SEQUENCE_LENGTH": 3}
        reg = FakeRegistry(weapon_boxes=[(0, 0, 9, 9, 0.9)], violence_scores=[0.9] * 20)
        a = FrameAnalyzer(reg, cfg)
        results = [a.analyze(FRAME) for _ in range(4)]
        self.assertTrue(results[-1].violence)        # 1 violent evaluation is enough for violence...
        self.assertFalse(results[1].weapon)          # ...while weapons still need 3 of 5

    def test_falls_back_to_shared_smoothing_when_not_configured(self):
        a = FrameAnalyzer(FakeRegistry(), CFG)
        self.assertEqual(a._violence_window.window, CFG["SMOOTHING_WINDOW"])
        self.assertEqual(a._violence_window.min_hits, CFG["SMOOTHING_MIN_HITS"])

    def test_violence_ready_flag_follows_the_first_prediction(self):
        reg = FakeRegistry(violence_scores=[0.2] * 5)
        a = FrameAnalyzer(reg, {**CFG, "VIOLENCE_SEQUENCE_LENGTH": 4, "VIOLENCE_STRIDE": 2})
        early = [a.analyze(FRAME) for _ in range(3)]
        self.assertTrue(all(r.violence_enabled and not r.violence_ready for r in early))
        a.analyze(FRAME)                                  # frame 4: buffer full and 4 % 2 == 0
        r = a.analyze(FRAME)
        self.assertTrue(r.violence_ready)
        self.assertAlmostEqual(r.violence_confidence, 0.2)
