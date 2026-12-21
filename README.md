# SentinelAI

**Real-time weapon and violence detection for CCTV streams.**

A Django web app that watches camera streams in real time, detects **weapons** (YOLO) and
**violence** (CNN-LSTM), raises an on-screen + audible alert, and stores a screenshot and a video
clip of every incident for later review.

## Features
- Multi-camera: webcam, RTSP/HTTP stream, or demo video file; each camera has its own detection pipeline
- Real-time MJPEG live view with alert banner and browser-side alarm sound
- Evidence recording: clip = 3 s *before* + 12 s *after* the trigger, converted to browser-playable H.264 with a bundled ffmpeg (no manual install), plus screenshot and confidence score
- Temporal smoothing (k-of-n) to cut false alarms from single noisy frames
- Dashboard (totals, 7-day chart), filterable/paginated event history, in-page video player with seeking
- Accounts with per-user data isolation, password validation, login throttling, authenticated media delivery

## Architecture

```
Browser ──HTTP──▶ Django views (auth, pages, JSON status, MJPEG, media)
                      │ read latest JPEG / status only
                      ▼
              StreamManager ──▶ CameraStream (1 thread per camera)
                                   ├─ cv2.VideoCapture (webcam / RTSP / file)
                                   ├─ FrameAnalyzer (per camera: buffers + smoothing)
                                   │     └─ ModelRegistry (YOLO + Keras, loaded once, lazily)
                                   ├─ pre-event ring buffer → clip writer → ffmpeg/H.264
                                   └─ event_sink ─▶ Event row + files in MEDIA_ROOT (private)
```

Key rules: the web layer never runs inference; no mutable state is shared between cameras or users;
a stream starts with its first viewer and stops itself shortly after the last one leaves.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # Windows: copy .env.example .env
python manage.py migrate
python manage.py createsuperuser                         # optional, for /admin/
python manage.py runserver
```

Open http://127.0.0.1:8000, sign up, and a "Default webcam" camera (source `0`) is created for you
(accounts without any camera get one automatically the first time they open **Live**).

**Verify your setup first** (recommended):
```bash
python manage.py check_setup
```
It reports OK / WARN / FAIL for Python version, installed packages, model files, the video converter,
the H.264 encoder and the webcam, with a fix hint for anything missing.

**Model files** (not in the repo): put `best.pt` and `best_violence_model.keras` in `models/`
(see `models/README.md`) or set `WEAPON_MODEL_PATH` / `VIOLENCE_MODEL_PATH` in `.env`.
If a model is missing, the live page shows a clear error instead of crashing.

**Try it without a webcam or models**
```bash
python scripts/make_demo_video.py        # creates sample_videos/demo.mp4
# in .env set DETECTION_ENABLED=0 to stream without models
```
Then add a camera named anything with source `demo.mp4`.

Video clips are re-encoded to H.264 so every browser can play them. The `imageio-ffmpeg` package in
`requirements.txt` ships its own ffmpeg, so nothing extra has to be installed (a system ffmpeg is used if present).

## Configuration (`.env`)

| Variable | Purpose |
|---|---|
| `DJANGO_DEBUG`, `DJANGO_SECRET_KEY`, `DJANGO_ALLOWED_HOSTS` | Core settings. The app refuses to start without a secret key when `DEBUG=0` |
| `WEAPON_MODEL_PATH`, `VIOLENCE_MODEL_PATH` | Model locations (relative to project root, or absolute) |
| `WEAPON_CONF_THRESHOLD`, `VIOLENCE_THRESHOLD` | Detection thresholds |
| `SMOOTHING_WINDOW`, `SMOOTHING_MIN_HITS` | Alert only if ≥ HITS of the last WINDOW checks are positive |
| `VIOLENCE_STRIDE` | Run the CNN-LSTM every N frames (performance) |
| `VIOLENCE_BGR_TO_RGB` | Set `1` if the violence model was trained on RGB frames |
| `DETECTION_ENABLED` | `0` = stream only |
| Streaming timings | `STREAM` dict in `settings.py` (pre/post seconds, cooldown, idle timeout…) |

## Tests

```bash
python manage.py test detection
```
Automated tests: auth + lockout, user isolation, protected media + Range requests, camera-source validation
(path traversal), smoothing and analyzer logic, and **end-to-end stream tests on a synthetic video**
(event recording, pre-event footage, cooldown, idle shutdown, offline/error handling).
plus the bundled-ffmpeg conversion and the `check_setup` command.
The AI models are mocked, so the suite runs without TensorFlow/Ultralytics weights.

## What changed vs. the first version

| Problem in the original | Fix |
|---|---|
| Hard-coded `C:\Users\...` model paths, no requirements | Configurable paths, `requirements.txt`, `.env`, README |
| Module-level globals shared by all users/tabs | One `CameraStream` + `FrameAnalyzer` per camera |
| Inference and video encoding inside the HTTP request; camera never released | Background worker threads, viewer counting, auto-stop, clean shutdown |
| Models loaded at import time | Lazy `ModelRegistry`, clear error if a file is missing |
| Single server webcam (`VideoCapture(0)`) | `Camera` model: webcam / RTSP / HTTP / demo file |
| `models.py` out of sync with migration 0003 | Models match migrations; `0004` adds constraints/indexes; `makemigrations --check` is clean |
| Committed `SECRET_KEY`, `DEBUG=True`, admin password in a comment | Environment-based settings, secrets removed |
| Delete via GET, `.get()` → 500, logout via GET | POST + CSRF, `get_object_or_404`, POST logout |
| `/media/` publicly readable | Media served only by an owner-checked view (with Range support) |
| Weak signup, no throttling | Password validators, confirm field, unique email, lockout after repeated failures |
| `mp4v` clips unplayable in browsers; files stored twice; fixed 20 FPS | H.264 via bundled ffmpeg, single copy, real measured FPS, unique names |
| Accounts without a camera could not open the Live page | Default webcam is created automatically |
| Hard to tell why setup fails on a new machine | `manage.py check_setup` diagnoses packages, models, converter, camera |
| Alert on any single frame; no confidence saved | k-of-n smoothing; confidence stored per event |
| Server-side `pygame` alarm | Browser-side audio (works when deployed) |
| Inline `onclick` with template data | `data-*` attributes + `textContent` |
| No tests, `print` logging | Automated test suite, `logging` |

## Known limitations / next steps
- **Not validated against the real model files** (they were not provided). Check `VIOLENCE_BGR_TO_RGB`
  and thresholds against your training pipeline, and measure precision/recall on a held-out set.
- Stream workers live in the web process, so run **one** server process (e.g. `runserver`, or one
  worker). For scale, move workers to a separate service (Celery/Redis or a dedicated process) and
  push status over WebSockets (Django Channels).
- Camera URLs are user-supplied. Fine for a single-tenant install; in a multi-tenant deployment
  restrict who may add network cameras (SSRF consideration).
- Ideas: email/Telegram alerts, password reset, GPU inference batching, evaluation notebook, Docker.
