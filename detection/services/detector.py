"""AI detection layer.

* ``ModelRegistry``  - loads the two heavy models once per process (lazily,
                        thread-safe) and exposes small prediction helpers.
* ``FrameAnalyzer``  - one per camera stream. Owns the per-camera frame buffer
                        and smoothing state, so cameras/users never share state.
* ``NullAnalyzer``   - no-op analyzer to run the app without model files.
"""
import logging
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np
from django.conf import settings

logger = logging.getLogger("detection.detector")


class ModelLoadError(RuntimeError):
    """Raised when a model file is missing or cannot be loaded."""


@dataclass
class Detection:
    weapon: bool = False
    weapon_confidence: float = 0.0
    boxes: list = field(default_factory=list)      # [(x1, y1, x2, y2, conf), ...] raw per-frame boxes
    weak_boxes: list = field(default_factory=list)  # below the threshold: shown in yellow, never alert
    violence: bool = False
    violence_confidence: float = 0.0
    violence_enabled: bool = False      # this analyzer runs a violence model at all
    violence_ready: bool = False        # at least one prediction has been made (buffer was full)
    people: int = -1                    # people seen recently (-1 = people check is off)

    @property
    def threat(self) -> bool:
        return self.weapon or self.violence

    @property
    def event_type(self) -> str | None:
        if self.weapon:
            return "weapon"
        if self.violence:
            return "violence"
        return None

    @property
    def confidence(self) -> float:
        if self.weapon:
            return self.weapon_confidence
        if self.violence:
            return self.violence_confidence
        return 0.0


class ModelRegistry:
    """Lazy, process-wide holder of the weapon (YOLO) and violence (Keras) models."""

    def __init__(self):
        self._lock = threading.Lock()
        # One lock per model (predict is not guaranteed thread-safe), but NOT shared between the
        # two models: weapon detection must never wait for a slow violence prediction.
        self._weapon_lock = threading.Lock()
        self._violence_lock = threading.Lock()
        self._weapon = None
        self._violence = None
        self._person = None
        self._person_lock = threading.Lock()

    def _load_weapon(self):
        path = settings.WEAPON_MODEL_PATH
        if not path.is_file():
            raise ModelLoadError(f"Weapon model not found: {path}")
        from ultralytics import YOLO  # heavy import, keep lazy

        logger.info("Loading weapon model from %s", path)
        return YOLO(str(path))

    def _load_violence(self):
        path = settings.VIOLENCE_MODEL_PATH
        if not path.is_file():
            raise ModelLoadError(f"Violence model not found: {path}")
        from tensorflow.keras.models import load_model  # heavy import, keep lazy

        logger.info("Loading violence model from %s", path)
        return load_model(str(path))

    def preload(self) -> None:
        with self._lock:
            if self._weapon is None:
                self._weapon = self._load_weapon()
            if self._violence is None:
                self._violence = self._load_violence()

    def detect_weapons(self, frame, conf: float):
        """Return [(x1, y1, x2, y2, confidence), ...] for one BGR frame."""
        self.preload()
        with self._weapon_lock:
            results = self._weapon(frame, conf=conf, verbose=False)
        boxes = []
        if results:
            for box in results[0].boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                boxes.append((x1, y1, x2, y2, float(box.conf[0])))
        return boxes

    def _standard_model(self):
        """The small standard YOLOv8 (COCO) model. Caller must hold self._person_lock."""
        if self._person is None:
            from ultralytics import YOLO  # heavy import, keep lazy

            name = settings.DETECTION.get("PERSON_MODEL", "yolov8n.pt")
            logger.info("Loading standard model %s", name)
            self._person = YOLO(name)
        return self._person

    def count_people(self, frame, conf: float = 0.35) -> int:
        """Number of people in the frame (COCO 'person' class)."""
        with self._person_lock:
            results = self._standard_model()(frame, classes=[0], conf=conf, imgsz=416, verbose=False)
        return len(results[0].boxes) if results else 0

    def detect_standard_knives(self, frame, conf: float):
        """Knives found by the standard COCO model (class 43), same box format as detect_weapons."""
        with self._person_lock:
            results = self._standard_model()(frame, classes=[43], conf=conf, imgsz=640, verbose=False)
        boxes = []
        if results:
            for box in results[0].boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                boxes.append((x1, y1, x2, y2, float(box.conf[0])))
        return boxes

    def predict_violence(self, batch: np.ndarray) -> float:
        """batch shape: (1, SEQ, H, W, 3). Returns probability of violence."""
        self.preload()
        with self._violence_lock:
            pred = self._violence(batch, training=False).numpy()
        return float(pred[0][0])


model_registry = ModelRegistry()


class FrameAnalyzer:
    """Runs both detectors on a camera's frames with temporal smoothing.

    Performance design:
      * YOLO runs on every ``WEAPON_STRIDE``-th frame; boxes are reused in between.
      * The CNN-LSTM (the slow one) runs in a background thread so the video never waits
        for it. If a previous prediction is still running, the next one is skipped.
    """

    def __init__(self, registry: ModelRegistry | None = None, config: dict | None = None, clock=time.monotonic):
        from .smoothing import HitWindow

        self.registry = registry or model_registry
        self.cfg = config or settings.DETECTION
        self._weapon_window = HitWindow(self.cfg["SMOOTHING_WINDOW"], self.cfg["SMOOTHING_MIN_HITS"])
        self._violence_window = HitWindow(
            self.cfg.get("VIOLENCE_SMOOTHING_WINDOW", self.cfg["SMOOTHING_WINDOW"]),
            self.cfg.get("VIOLENCE_SMOOTHING_MIN_HITS", self.cfg["SMOOTHING_MIN_HITS"]),
        )
        self._violence_ready = False
        sample_fps = float(self.cfg.get("VIOLENCE_SAMPLE_FPS", 0) or 0)
        self._sample_interval = 1.0 / sample_fps if sample_fps > 0 else 0.0
        self._next_sample_at = 0.0
        self._samples = 0                       # frames fed to the violence buffer so far
        self._clock = clock
        self._buffer = deque(maxlen=self.cfg["VIOLENCE_SEQUENCE_LENGTH"])
        self._frame_index = 0
        self._weapon_stride = max(1, int(self.cfg.get("WEAPON_STRIDE", 1)))
        self._last_boxes: list = []
        self._last_weak: list = []
        self._violence_score = 0.0
        self._lock = threading.Lock()           # guards the violence score/window (set by a worker thread)
        self._executor = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="violence")
            if self.cfg.get("VIOLENCE_ASYNC", False) else None
        )
        self._pending = None
        self._min_people = int(self.cfg.get("VIOLENCE_MIN_PEOPLE", 0) or 0)
        self._people_stride = max(1, int(self.cfg.get("PERSON_STRIDE", 8)))
        self._people_hold = float(self.cfg.get("PERSON_HOLD_SECONDS", 6.0))
        self._people_seen: deque = deque()          # (time, count)
        self._people_ok = self._min_people > 0      # set False if the person model cannot load
        self._use_standard = bool(self.cfg.get("WEAPON_USE_STANDARD", False))
        self._standard_thr = float(self.cfg.get("STANDARD_KNIFE_THRESHOLD", 0.5))

    def _people_recent(self) -> int:
        now = self._clock()
        while self._people_seen and now - self._people_seen[0][0] > self._people_hold:
            self._people_seen.popleft()
        return max((n for _, n in self._people_seen), default=0)

    def _update_people(self, frame) -> None:
        if not self._people_ok or (self._frame_index - 1) % self._people_stride != 0:
            return
        try:
            self._people_seen.append((self._clock(), self.registry.count_people(frame)))
        except Exception:  # noqa: BLE001 - never let the helper model break the stream
            logger.exception("Person check failed; violence alerts will not require 2 people")
            self._people_ok = False

    def _people_gate_open(self) -> bool:
        return self._min_people <= 0 or not self._people_ok or self._people_recent() >= self._min_people

    def warm_up(self) -> None:
        self.registry.preload()

    def close(self) -> None:
        if self._executor:
            self._executor.shutdown(wait=False, cancel_futures=True)

    def wait_idle(self, timeout: float = 10.0) -> None:
        """Block until a background violence prediction finishes (used by tests)."""
        pending = self._pending
        if pending is not None:
            pending.result(timeout=timeout)

    def analyze(self, frame) -> Detection:
        self._frame_index += 1

        # -- weapon: every WEAPON_STRIDE-th frame; reuse the last boxes in between ------
        if (self._frame_index - 1) % self._weapon_stride == 0:
            thr = self.cfg["WEAPON_CONF_THRESHOLD"]
            low = min(thr, self.cfg.get("WEAPON_PREVIEW_CONF", 0.0) or thr)
            found = self.registry.detect_weapons(frame, low)
            strong = [b for b in found if b[4] >= thr]
            weak = [b for b in found if b[4] < thr]
            if self._use_standard:
                try:
                    low_std = min(self._standard_thr, self.cfg.get("WEAPON_PREVIEW_CONF", 0.0) or self._standard_thr)
                    std = self.registry.detect_standard_knives(frame, low_std)
                    strong += [b for b in std if b[4] >= self._standard_thr]
                    weak += [b for b in std if b[4] < self._standard_thr]
                except Exception:  # noqa: BLE001 - the helper model must never break the stream
                    logger.exception("Standard knife check failed; continuing with the custom model only")
                    self._use_standard = False
            self._last_boxes = strong
            self._last_weak = weak
            self._weapon_window.update(bool(self._last_boxes))
        boxes = self._last_boxes
        weapon_conf = max((b[4] for b in boxes), default=0.0)

        self._update_people(frame)

        # -- violence: sliding window of frames, evaluated every N frames -------------
        now = self._clock()
        if self._sample_interval == 0.0 or now >= self._next_sample_at:
            self._next_sample_at = now + self._sample_interval
            size = self.cfg["VIOLENCE_IMG_SIZE"]
            small = cv2.resize(frame, (size, size))
            if self.cfg["VIOLENCE_BGR_TO_RGB"]:
                small = small[..., ::-1]
            self._buffer.append(small.astype(np.float32) / 255.0)
            self._samples += 1
            sampled = True
        else:
            sampled = False

        if (
            sampled
            and len(self._buffer) == self._buffer.maxlen
            and self._samples % self.cfg["VIOLENCE_STRIDE"] == 0
        ):
            batch = np.expand_dims(np.stack(self._buffer), axis=0)
            if self._executor is None:
                self._score_violence(batch)
            elif self._pending is None or self._pending.done():
                self._pending = self._executor.submit(self._score_violence, batch)
                self._pending.add_done_callback(self._log_violence_errors)

        with self._lock:
            return Detection(
                weapon=self._weapon_window.active,
                weapon_confidence=weapon_conf,
                boxes=boxes,
                weak_boxes=self._last_weak,
                violence=self._violence_window.active,
                violence_confidence=self._violence_score,
                violence_enabled=True,
                violence_ready=self._violence_ready,
                people=self._people_recent() if (self._min_people > 0 and self._people_ok) else -1,
            )

    def _score_violence(self, batch) -> None:
        score = self.registry.predict_violence(batch)
        with self._lock:
            self._violence_score = score
            self._violence_ready = True
            self._violence_window.update(score > self.cfg["VIOLENCE_THRESHOLD"] and self._people_gate_open())

    @staticmethod
    def _log_violence_errors(future) -> None:
        exc = future.exception()
        if exc is not None:
            logger.error("Violence prediction failed: %s", exc)


class NullAnalyzer:
    """Used when DETECTION_ENABLED=0: streams video without running any model."""

    def warm_up(self) -> None:
        pass

    def analyze(self, frame) -> Detection:
        return Detection()


def default_analyzer_factory():
    if not settings.DETECTION.get("ENABLED", True):
        return NullAnalyzer()
    return FrameAnalyzer()
