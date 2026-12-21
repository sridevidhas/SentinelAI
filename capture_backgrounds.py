"""Captures ~120 'no weapon' webcam photos into the 'backgrounds' folder (about 90 seconds).
Run:  python capture_backgrounds.py
While it runs: tilt the camera at the ceiling lights, show your face, hands, the room, a door,
and a phone showing NON-weapon pictures. Move around - variety matters."""
import os, time
import cv2

os.makedirs("backgrounds", exist_ok=True)
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    raise SystemExit("Cannot open the webcam. Stop the running server first (Ctrl+C), then retry.")
print("Capturing... move the camera around slowly.")
saved = 0
while saved < 120:
    ok, frame = cap.read()
    if ok:
        cv2.imwrite(f"backgrounds/bg_{int(time.time()*1000)}.jpg", frame)
        saved += 1
        if saved % 20 == 0:
            print(saved, "photos")
    time.sleep(0.75)
cap.release()
print("Done. 120 photos saved in 'backgrounds'.")
