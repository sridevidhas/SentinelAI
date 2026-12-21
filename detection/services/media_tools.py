"""Helpers for turning OpenCV's clips into browser-playable H.264 video."""
import logging
import shutil
import subprocess
from pathlib import Path

logger = logging.getLogger("detection.media")


def find_ffmpeg() -> str | None:
    """System ffmpeg if installed, otherwise the binary bundled with ``imageio-ffmpeg``."""
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg

        bundled = imageio_ffmpeg.get_ffmpeg_exe()
        return bundled if bundled and Path(bundled).exists() else None
    except Exception:  # noqa: BLE001 - package missing or binary unavailable
        return None


def needs_retiming(nominal_fps: float | None, real_fps: float | None, tolerance: float = 0.05) -> bool:
    return bool(nominal_fps and real_fps and abs(real_fps - nominal_fps) / nominal_fps > tolerance)


def transcode_to_h264(src: Path, ffmpeg: str | None = None,
                      nominal_fps: float | None = None, real_fps: float | None = None) -> Path:
    """Re-encode ``src`` to H.264/yuv420p with fast-start. Returns the new file (or ``src`` on failure).

    OpenCV stamps every frame with the fps it was *told* (``nominal_fps``). When the camera
    pipeline actually delivered ``real_fps`` frames per second, playback would be too fast
    (or too slow). Passing both retimes the clip so it lasts as long as the scene did.
    """
    ffmpeg = ffmpeg or find_ffmpeg()
    if not ffmpeg:
        logger.warning("No ffmpeg available; clip stays mp4v and may not play in browsers. "
                       "Run: pip install imageio-ffmpeg")
        return src
    dst = src.with_name(src.stem + "_h264.mp4")
    video_filter = "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    rate_args: list[str] = []
    if needs_retiming(nominal_fps, real_fps):
        video_filter = f"setpts={nominal_fps / real_fps:.6f}*PTS," + video_filter
        rate_args = ["-r", f"{real_fps:.3f}"]
    cmd = [
        ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
        "-vf", video_filter, *rate_args,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=180)
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("ffmpeg transcode failed (%s); keeping original clip.", exc)
        dst.unlink(missing_ok=True)
        return src
    src.unlink(missing_ok=True)
    return dst
