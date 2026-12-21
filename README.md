SentinelAI

Real-time weapon and violence detection for CCTV streams.

A Django web app that watches camera streams in real time, detects weapons (fine-tuned YOLOv8s plus the standard YOLOv8 knife class) and violence (CNN-LSTM), raises an on-screen and audible alert, and stores a screenshot and a video clip of every incident for later review.

Features
Multi-camera: webcam, RTSP/HTTP stream, or demo video file; each camera has its own detection pipeline
Real-time MJPEG live view with alert banner, browser-side alarm sound and on-screen scores (weak 0.46 boxes show what the model is unsure about, violence 0.31 | people 2 shows why an alert fired)
Evidence recording: clip = 3 s before + 12 s after the trigger, converted to browser-playable H.264 with a bundled ffmpeg (no manual install), plus screenshot and confidence score
False-alarm control: k-of-n temporal smoothing, confidence thresholds, and a "2+ people in view" rule for violence
Built for slow CPUs: frame skipping, background violence inference, frame downscaling, newest-frame-only grabbing
Dashboard (totals, 7-day chart), filterable/paginated event history, in-page video player with seeking
Accounts with per-user data isolation, password validation, login throttling, authenticated media delivery
Model results

Weapon detector: YOLOv8s fine-tuned on about 3,600 merged public images (classes gun, knife), evaluated on 897 held-out images from the same sources.

Class	Precision	Recall	mAP50
all	0.88	0.77	0.85
gun	0.86	0.73	0.82
knife	0.90	0.81	0.88

The knife class is far larger than the gun class (840 vs 57 test images), so the gun score is less reliable. These numbers describe the datasets, not live webcam footage. Real-world accuracy depends on camera quality, distance and lighting. For everyday knives the app also runs the standard COCO YOLOv8 knife class.

Violence detector: Keras CNN-LSTM on 40-frame windows of 96x96 frames. It is the weaker part of the system and no accuracy figure is claimed for it (see limitations).

Architecture
Browser ──HTTP──▶ Django views (auth, pages, JSON status, MJPEG, media)
                      │ read latest JPEG / status only
                      ▼
              StreamManager ──▶ CameraStream (1 thread per camera)
                                   ├─ cv2.VideoCapture (webcam / RTSP / file)
                                   ├─ FrameAnalyzer (per camera: buffers + smoothing)
                                   │     └─ ModelRegistry (YOLO + Keras, loaded once, lazily)
                                   ├─ pre-event ring buffer → clip writer → ffmpeg/H.264
                                   └─ event_sink ─▶ Event row + files in MEDIA_ROOT (private)

Key rules: the web layer never runs inference; no mutable state is shared between cameras or users; a stream starts with its first viewer and stops itself shortly after the last one leaves.

Quick start
bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # Windows: copy .env.example .env
python manage.py migrate
python manage.py createsuperuser                         # optional, for /admin/
python manage.py runserver

Open http://127.0.0.1:8000, sign up, and a "Default webcam" camera (source 0) is created for you (accounts without any camera get one automatically the first time they open Live).

Verify your setup first (recommended):

bash
python manage.py check_setup

It reports OK / WARN / FAIL for Python version, installed packages, model files, the video converter, the H.264 encoder and the webcam, with a fix hint for anything missing.

Model files (not in the repo): put best.pt and best_violence_model.keras in models/ (see models/README.md) or set WEAPON_MODEL_PATH / VIOLENCE_MODEL_PATH in .env. If a model is missing, the live page shows a clear error instead of crashing.

Try it without a webcam or models

bash
python scripts/make_demo_video.py        # creates sample_videos/demo.mp4
# in .env set DETECTION_ENABLED=0 to stream without models

Then add a camera named anything with source demo.mp4.

Video clips are re-encoded to H.264 so every browser can play them. The imageio-ffmpeg package in requirements.txt ships its own ffmpeg, so nothing extra has to be installed (a system ffmpeg is used if present).

Configuration (.env)
Variable	Purpose
DJANGO_DEBUG, DJANGO_SECRET_KEY, DJANGO_ALLOWED_HOSTS	Core settings. The app refuses to start without a secret key when DEBUG=0
WEAPON_MODEL_PATH, VIOLENCE_MODEL_PATH	Model locations (relative to project root, or absolute)
WEAPON_CONF_THRESHOLD, VIOLENCE_THRESHOLD	Detection thresholds
SMOOTHING_WINDOW, SMOOTHING_MIN_HITS	Alert only if ≥ HITS of the last WINDOW checks are positive
VIOLENCE_STRIDE	Run the CNN-LSTM every N sampled frames (performance)
VIOLENCE_SAMPLE_FPS	Frames per second fed to the violence model (0 = every processed frame)
VIOLENCE_SMOOTHING_WINDOW, VIOLENCE_SMOOTHING_MIN_HITS	Same k-of-n rule for violence
VIOLENCE_MIN_PEOPLE	Violence alerts need at least this many people in view (0 = off)
WEAPON_STRIDE	Run the weapon model on every Nth frame (performance)
WEAPON_USE_STANDARD, STANDARD_KNIFE_THRESHOLD	Also use the standard YOLOv8 knife class
FRAME_MAX_WIDTH	Frames are shrunk to this width before analysis and recording
SHOW_SCORES	Draw scores and weak detections on the video
VIOLENCE_BGR_TO_RGB	Set 1 if the violence model was trained on RGB frames
DETECTION_ENABLED	0 = stream only
Streaming timings	STREAM dict in settings.py (pre/post seconds, cooldown, idle timeout…)
Diagnostics and training tools
bash
python manage.py check_setup                    # packages, models, converter, H.264, webcam
python manage.py benchmark                      # model speed on this computer + weapon class names
python manage.py violence_probe clip.mp4        # test the violence model on a video file

Weapon model training (CPU is enough for a short fine-tune; see the scripts in training/):

bash
python training/train_weapon_local.py           # download public datasets, merge, fine-tune from models/best.pt
python training/finetune_backgrounds.py         # add your own "no weapon" photos to cut false alarms

Training needs a free Roboflow API key in the environment variable ROBOFLOW_API_KEY.

Performance notes
On the development laptop (4-core i3, no GPU) the violence model took 85 s per window until oneDNN was disabled (TF_ENABLE_ONEDNN_OPTS=0, now set automatically in settings.py), then about 5 s. Live view went from about 1 fps to 5-9 fps with the grabber thread, frame skipping and background inference.
Tests
bash
python manage.py test detection

103 automated tests: auth + lockout, user isolation, protected media + Range requests, camera-source validation (path traversal), smoothing and analyzer logic, and end-to-end stream tests on a synthetic video (event recording, pre-event footage, cooldown, idle shutdown, offline/error handling), plus the bundled-ffmpeg conversion and the check_setup command. The AI models are mocked, so the suite runs without TensorFlow/Ultralytics weights.

What changed vs. the first version
Problem in the original	Fix
Hard-coded C:\Users\... model paths, no requirements	Configurable paths, requirements.txt, .env, README
Module-level globals shared by all users/tabs	One CameraStream + FrameAnalyzer per camera
Inference and video encoding inside the HTTP request; camera never released	Background worker threads, viewer counting, auto-stop, clean shutdown
Models loaded at import time	Lazy ModelRegistry, clear error if a file is missing
Single server webcam (VideoCapture(0))	Camera model: webcam / RTSP / HTTP / demo file
models.py out of sync with migration 0003	Models match migrations; 0004 adds constraints/indexes; makemigrations --check is clean
Committed SECRET_KEY, DEBUG=True, admin password in a comment	Environment-based settings, secrets removed
Delete via GET, .get() → 500, logout via GET	POST + CSRF, get_object_or_404, POST logout
/media/ publicly readable	Media served only by an owner-checked view (with Range support)
Weak signup, no throttling	Password validators, confirm field, unique email, lockout after repeated failures
mp4v clips unplayable in browsers; files stored twice; fixed 20 FPS	H.264 via bundled ffmpeg, single copy, real measured FPS, unique names
Accounts without a camera could not open the Live page	Default webcam is created automatically
Hard to tell why setup fails on a new machine	manage.py check_setup diagnoses packages, models, converter, camera
Alert on any single frame; no confidence saved	k-of-n smoothing; confidence stored per event
Server-side pygame alarm	Browser-side audio (works when deployed)
Inline onclick with template data	data-* attributes + textContent
No tests, print logging	Automated test suite, logging
Known limitations / next steps
Violence detection is unreliable. The CNN-LSTM sometimes gives high scores for normal footage (one person close to the camera) and low scores for a fight filmed off a phone screen. The "2+ people" rule and thresholds reduce false alarms but do not fix the model. Best next step: retrain it with more varied non-violence footage and report precision/recall on a held-out set.
Weapon detection is trained on a small dataset: guns are under-represented, and swords/machetes are not covered by either model. Testing a webcam against a phone screen is harsher than real CCTV footage.
Stream workers live in the web process, so run one server process (e.g. runserver, or one worker). For scale, move workers to a separate service (Celery/Redis or a dedicated process) and push status over WebSockets (Django Channels).
Camera URLs are user-supplied. Fine for a single-tenant install; in a multi-tenant deployment restrict who may add network cameras (SSRF consideration).
Ideas: email/Telegram alerts, password reset, GPU inference batching, Docker, evaluation notebook.