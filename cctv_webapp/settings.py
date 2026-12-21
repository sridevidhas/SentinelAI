"""
Django settings for cctv_webapp.

All environment-specific values come from environment variables (optionally
loaded from a local ".env" file) so no secrets live in the source code.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# oneDNN made the violence model ~15x slower on some CPUs; must be set before TensorFlow loads.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


# --------------------------------------------------------------------------- #
# Tiny .env loader (no extra dependency). Real environment variables win.
# --------------------------------------------------------------------------- #
def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv(BASE_DIR / ".env")


def env_bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(int(default))).strip().lower() in {"1", "true", "yes", "on"}


def env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def env_int(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    if not value:
        return default
    path = Path(value)
    return path if path.is_absolute() else BASE_DIR / path


# --------------------------------------------------------------------------- #
# Core / security
# --------------------------------------------------------------------------- #
DEBUG = env_bool("DJANGO_DEBUG", False)

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "")
if not SECRET_KEY:
    if DEBUG:
        # Development-only fallback; production must set DJANGO_SECRET_KEY.
        SECRET_KEY = "dev-only-insecure-key-do-not-use-in-production"
    else:
        raise RuntimeError(
            "DJANGO_SECRET_KEY is not set. Copy .env.example to .env (set DJANGO_DEBUG=1 for local "
            "development) or export DJANGO_SECRET_KEY."
        )

ALLOWED_HOSTS = [h.strip() for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",") if h.strip()]

if not DEBUG:
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_CONTENT_TYPE_NOSNIFF = True
    SECURE_HSTS_SECONDS = 3600

SESSION_COOKIE_HTTPONLY = True
SESSION_COOKIE_SAMESITE = "Lax"
X_FRAME_OPTIONS = "DENY"


# --------------------------------------------------------------------------- #
# Applications
# --------------------------------------------------------------------------- #
INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "detection.apps.DetectionConfig",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "cctv_webapp.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "cctv_webapp.wsgi.application"
ASGI_APPLICATION = "cctv_webapp.asgi.application"


# --------------------------------------------------------------------------- #
# Database / cache
# --------------------------------------------------------------------------- #
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
        # Detection threads write events while the web threads read.
        "OPTIONS": {"timeout": 20},
    }
}

# Used for login throttling (per-process; swap for Redis when scaling out).
CACHES = {"default": {"BACKEND": "django.core.cache.backends.locmem.LocMemCache"}}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #
AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator", "OPTIONS": {"min_length": 8}},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LOGIN_URL = "login"
LOGIN_REDIRECT_URL = "home"
LOGOUT_REDIRECT_URL = "login"

# Brute-force protection: lock a (username, IP) pair after N failures.
LOGIN_MAX_ATTEMPTS = env_int("LOGIN_MAX_ATTEMPTS", 5)
LOGIN_LOCKOUT_SECONDS = env_int("LOGIN_LOCKOUT_SECONDS", 300)


# --------------------------------------------------------------------------- #
# i18n
# --------------------------------------------------------------------------- #
LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True


# --------------------------------------------------------------------------- #
# Static / media
# MEDIA is *not* routed publicly: recordings are served by an authenticated,
# ownership-checked view (detection.views.event_media).
# --------------------------------------------------------------------------- #
STATIC_URL = "static/"
STATIC_ROOT = BASE_DIR / "staticfiles"
MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"


# --------------------------------------------------------------------------- #
# Detection configuration
# --------------------------------------------------------------------------- #
WEAPON_MODEL_PATH = env_path("WEAPON_MODEL_PATH", BASE_DIR / "models" / "best.pt")
VIOLENCE_MODEL_PATH = env_path("VIOLENCE_MODEL_PATH", BASE_DIR / "models" / "best_violence_model.keras")

DETECTION = {
    "ENABLED": env_bool("DETECTION_ENABLED", True),   # 0 = stream only, no models needed
    "WEAPON_CONF_THRESHOLD": env_float("WEAPON_CONF_THRESHOLD", 0.5),
    # With SHOW_SCORES on, weaker boxes (>= this) are drawn in yellow so you can tune the threshold.
    "WEAPON_PREVIEW_CONF": 0.25 if env_bool("SHOW_SCORES", True) else 0.0,
    "VIOLENCE_THRESHOLD": env_float("VIOLENCE_THRESHOLD", 0.5),
    # A fight needs at least this many people in view (0 = don't check). Uses a small standard YOLO model.
    "VIOLENCE_MIN_PEOPLE": env_int("VIOLENCE_MIN_PEOPLE", 2),
    "PERSON_MODEL": os.environ.get("PERSON_MODEL", "yolov8n.pt"),
    # Also run the standard YOLOv8 'knife' class (good at everyday/kitchen knives) next to your own model.
    "WEAPON_USE_STANDARD": env_bool("WEAPON_USE_STANDARD", True),
    "STANDARD_KNIFE_THRESHOLD": env_float("STANDARD_KNIFE_THRESHOLD", 0.5),
    "PERSON_STRIDE": max(1, env_int("PERSON_STRIDE", 8)),
    "PERSON_HOLD_SECONDS": env_float("PERSON_HOLD_SECONDS", 6.0),
    "VIOLENCE_IMG_SIZE": 96,
    "VIOLENCE_SEQUENCE_LENGTH": 40,
    "WEAPON_STRIDE": max(1, env_int("WEAPON_STRIDE", 2)),        # run YOLO on every Nth frame
    # Time between the 40 frames the violence model sees. 0 = use every processed frame (speed depends
    # on the computer). Set e.g. 5 to feed it 5 frames per second regardless of how fast the PC is.
    "VIOLENCE_SAMPLE_FPS": env_float("VIOLENCE_SAMPLE_FPS", 0.0),
    "VIOLENCE_STRIDE": max(1, env_int("VIOLENCE_STRIDE", 10)),  # run the CNN-LSTM every N samples
    "VIOLENCE_ASYNC": env_bool("VIOLENCE_ASYNC", True),         # CNN-LSTM in a background thread
    "VIOLENCE_BGR_TO_RGB": env_bool("VIOLENCE_BGR_TO_RGB", False),
    "SMOOTHING_WINDOW": env_int("SMOOTHING_WINDOW", 5),          # weapon: alert if >= HITS of last WINDOW frames
    "SMOOTHING_MIN_HITS": env_int("SMOOTHING_MIN_HITS", 3),
    # Violence is evaluated far less often than weapons (every VIOLENCE_STRIDE frames), so it has
    # its own, smaller window: alert if >= HITS of the last WINDOW *evaluations* are above threshold.
    "VIOLENCE_SMOOTHING_WINDOW": env_int("VIOLENCE_SMOOTHING_WINDOW", 3),
    "VIOLENCE_SMOOTHING_MIN_HITS": env_int("VIOLENCE_SMOOTHING_MIN_HITS", 2),
}

STREAM = {
    "TARGET_FPS": 20,               # upper bound for file sources, clip fps fallback
    "SHOW_SCORES": env_bool("SHOW_SCORES", True),   # draw the live violence score on the video
    "MAX_FRAME_WIDTH": env_int("FRAME_MAX_WIDTH", 640),   # downscale bigger frames (0 = keep original)
    "JPEG_QUALITY": 80,
    "PRE_EVENT_SECONDS": 3,         # footage kept from *before* the trigger
    "POST_EVENT_SECONDS": 12,       # footage recorded after the trigger
    "EVENT_COOLDOWN_SECONDS": 20,   # minimum gap between two events on one camera
    "ALERT_HOLD_SECONDS": 3,        # keep the on-screen alert up this long
    "IDLE_TIMEOUT_SECONDS": 15,     # stop a stream this long after its last viewer left
    "RECONNECT_SECONDS": 3,         # wait before re-opening a dropped camera
    "MAX_FAILED_READS": 50,         # consecutive failed reads before reconnecting
}

# File-based camera sources (for demos/tests) must live inside this folder.
CAMERA_FILE_ROOT = BASE_DIR / "sample_videos"


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"std": {"format": "%(asctime)s %(levelname)s [%(name)s] %(message)s"}},
    "handlers": {"console": {"class": "logging.StreamHandler", "formatter": "std"}},
    "loggers": {
        "detection": {"handlers": ["console"], "level": "DEBUG" if DEBUG else "INFO", "propagate": False},
    },
}
