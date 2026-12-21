"""``python manage.py violence_probe VIDEO`` - what does the violence model say about this clip?

Runs the model directly on a video file (no camera, no web app) under several input
"recipes" and prints a comparison table. It answers questions such as:

  * Does the model recognise this fight at all?
  * Was it trained on RGB frames instead of OpenCV's BGR?
  * Does it need frames spaced like a slower/faster video than the camera delivers?

Use a clip of a fight (best: from the data the model was trained on) and a clip of
normal activity, and compare the two tables.
"""
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

SPACINGS = (("every frame", None), ("10 fps", 10.0), ("5 fps", 5.0), ("2 fps", 2.0))
COLOURS = (("BGR (as OpenCV reads)", False), ("RGB (swapped)", True))


@dataclass
class VariantResult:
    spacing: str
    colour: str
    window_seconds: float
    needed_seconds: float = 0.0          # shortest clip that yields one 40-frame window
    times: list = field(default_factory=list)
    scores: list = field(default_factory=list)

    @property
    def peak(self) -> float:
        return max(self.scores, default=0.0)

    @property
    def mean(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0

    def share_above(self, threshold: float) -> float:
        return float(np.mean([s > threshold for s in self.scores])) if self.scores else 0.0


def _load_model():
    path = Path(settings.VIOLENCE_MODEL_PATH)
    if not path.is_file():
        raise CommandError(f"Violence model not found: {path}")
    from tensorflow.keras.models import load_model

    return load_model(str(path))


def load_small_frames(video: Path, size: int, max_seconds: float):
    """Read the clip once and keep every frame as a small BGR image plus its timestamp."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise CommandError(f"Cannot open video: {video}")
    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, times = [], []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = index / native_fps
        if max_seconds and t > max_seconds:
            break
        frames.append(cv2.resize(frame, (size, size)))
        times.append(t)
        index += 1
    cap.release()
    if not frames:
        raise CommandError("The video has no readable frames.")
    return np.stack(frames), np.array(times), native_fps


def select_frames(times: np.ndarray, target_fps):
    """Indices of the frames to use when the clip is resampled to ``target_fps`` (None = all)."""
    if target_fps is None:
        return list(range(len(times)))
    picked, next_t = [], times[0]
    for i, t in enumerate(times):
        if t >= next_t - 1e-9:
            picked.append(i)
            next_t = t + 1.0 / target_fps
    return picked


def score_variant(model, small, times, spacing_name, target_fps, colour_name, swap_rgb,
                  seq_len, stride, batch_size=8) -> VariantResult:
    chosen = select_frames(times, target_fps)
    ends = list(range(seq_len - 1, len(chosen), stride))
    result = VariantResult(spacing_name, colour_name, window_seconds=0.0)
    native_fps = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 30.0
    result.needed_seconds = (seq_len - 1) / (target_fps or native_fps)
    if not ends:
        return result
    spans = [times[chosen[e]] - times[chosen[e - seq_len + 1]] for e in ends]
    result.window_seconds = float(np.mean(spans))
    for start in range(0, len(ends), batch_size):
        group = ends[start:start + batch_size]
        batch = np.stack([small[[chosen[i] for i in range(e - seq_len + 1, e + 1)]] for e in group])
        batch = batch.astype(np.float32) / 255.0
        if swap_rgb:
            batch = batch[..., ::-1]
        predictions = model.predict(np.ascontiguousarray(batch), verbose=0)
        for e, p in zip(group, predictions):
            result.times.append(float(times[chosen[e]]))
            result.scores.append(float(p[0]))
    return result


def probe_video(model, video: Path, stride: int, max_seconds: float):
    cfg = settings.DETECTION
    seq_len, size = cfg["VIOLENCE_SEQUENCE_LENGTH"], cfg["VIOLENCE_IMG_SIZE"]
    small, times, native_fps = load_small_frames(video, size, max_seconds)
    results = [
        score_variant(model, small, times, s_name, s_fps, c_name, swap, seq_len, stride)
        for s_name, s_fps in SPACINGS for c_name, swap in COLOURS
    ]
    return results, native_fps, float(times[-1])


class Command(BaseCommand):
    help = "Run the violence model on a video file under different input recipes and compare the scores."

    def add_arguments(self, parser):
        parser.add_argument("video", help="Path to a video file (mp4, avi, ...).")
        parser.add_argument("--stride", type=int, default=5, help="Evaluate every N selected frames (default 5).")
        parser.add_argument("--max-seconds", type=float, default=60.0, help="Only use the first N seconds (default 60).")
        parser.add_argument("--threshold", type=float, default=None, help="Alert threshold (default: VIOLENCE_THRESHOLD).")

    def handle(self, *args, **opts):
        video = Path(opts["video"])
        threshold = opts["threshold"] if opts["threshold"] is not None else settings.DETECTION["VIOLENCE_THRESHOLD"]
        self.stdout.write("Loading the violence model...")
        model = _load_model()
        self.stdout.write(f"Analysing {video.name} ...")
        results, native_fps, duration = probe_video(model, video, max(1, opts["stride"]), opts["max_seconds"])

        self.stdout.write(f"\nClip: {duration:.1f} s analysed, {native_fps:.0f} fps. Threshold: {threshold}")
        self.stdout.write("Each score is the model's answer for one 40-frame window.\n")
        header = f"{'frame spacing':<13} {'colour order':<22} {'window':>8} {'windows':>8} {'peak':>6} {'mean':>6} {'above thr.':>11}"
        self.stdout.write(header)
        self.stdout.write("-" * len(header))
        for r in results:
            if not r.scores:
                self.stdout.write(f"{r.spacing:<13} {r.colour:<22}   clip too short - needs at least {r.needed_seconds:.0f} s")
                continue
            self.stdout.write(
                f"{r.spacing:<13} {r.colour:<22} {r.window_seconds:>6.1f} s {len(r.scores):>8} "
                f"{r.peak:>6.2f} {r.mean:>6.2f} {r.share_above(threshold):>10.0%}"
            )

        usable = [r for r in results if r.scores]
        if not usable:
            shortest = min(r.needed_seconds for r in results)
            self.stdout.write(self.style.WARNING(
                f"\nThe clip is too short for even one 40-frame window. Use a clip of at least {shortest:.0f} s "
                "(about 25 s for the slow 2 fps rows). A screen recording of 40-60 s is ideal."))
            return
        default = next((r for r in usable if r.spacing == "every frame" and r.colour.startswith("BGR")), usable[0])
        best = max(usable, key=lambda r: r.mean)
        self.stdout.write("")
        if best is not default and best.mean - default.mean > 0.2:
            self.stdout.write(self.style.WARNING(
                f"The model scores this clip much higher with '{best.spacing}' frames in {best.colour.split()[0]} order "
                f"(mean {best.mean:.2f}) than with the app's current recipe (mean {default.mean:.2f}). "
                "That suggests the app's input differs from how the model was trained."))
        elif default.mean > threshold:
            self.stdout.write(self.style.SUCCESS(
                f"With the app's current recipe the model flags this clip (mean {default.mean:.2f})."))
        else:
            self.stdout.write(self.style.WARNING(
                f"No recipe makes the model flag this clip (best mean {best.mean:.2f}). "
                "Either it is not violence the model knows, or the model needs more/different training data."))
