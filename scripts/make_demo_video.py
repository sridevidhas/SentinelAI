"""Create sample_videos/demo.mp4 so you can try the app without a webcam or AI models.

    python scripts/make_demo_video.py

Then add a camera with source "demo.mp4" in the web UI.
"""
from pathlib import Path

import cv2
import numpy as np

out = Path(__file__).resolve().parent.parent / "sample_videos" / "demo.mp4"
out.parent.mkdir(exist_ok=True)

writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 20, (640, 360))
for i in range(200):
    frame = np.full((360, 640, 3), (40, 30, 20), np.uint8)
    x = 20 + (i * 4) % 480
    cv2.rectangle(frame, (x, 120), (x + 100, 220), (60, 200, 250), -1)
    cv2.putText(frame, "demo feed", (20, 330), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    writer.write(frame)
writer.release()
print(f"Wrote {out}")
