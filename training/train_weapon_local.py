r"""
Weapon model retraining for SentinelAI - runs locally in VS Code (CPU, no Colab).

Run from the project folder (where manage.py is), venv active:
    pip install roboflow
    python train_weapon_local.py

Needs a free Roboflow API key (roboflow.com -> Settings -> API Key). CPU training is slow:
expect roughly 1.5-3 hours. It saves models\\best_new.pt and never touches your current best.pt.
"""
import glob, os, shutil, subprocess, sys

ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY", "")
WORK = os.path.abspath("training_work")
MAX_TRAIN_IMAGES = 2500                   # keeps CPU training time bounded
# Pick datasets on https://universe.roboflow.com (search "weapon detection", open one,
# click Download Dataset -> YOLOv8 -> "show download code"). Copy workspace/project/version.
# Use 2-3 datasets so the model sees guns, knives, swords/machetes in many settings.
DATASETS = [
    # ("workspace", "project", version_number),
    ("newweapons", "weapon_detection_latest", 9),
    ("proj-dxefl", "dataset-for-knives-guns-and-fire-explosions", 5),
]
EPOCHS = 20
START_FROM = "models/best.pt"            # your current model (fine-tunes it)
BACKGROUNDS = "backgrounds"              # OPTIONAL: folder of ceiling/room photos with no weapon
# ---------------------------------------------------------------------------

for pkg in ("ultralytics", "roboflow"):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)
import random
random.seed(0)

from roboflow import Roboflow
from ultralytics import YOLO
import yaml

rf = Roboflow(api_key=ROBOFLOW_API_KEY)
downloaded = []
for ws, proj, ver in DATASETS:
    loc = f"{WORK}/ds_{proj}"
    if not os.path.exists(f"{loc}/data.yaml"):
        rf.workspace(ws).project(proj).version(ver).download("yolov8", location=loc)
    downloaded.append(loc)

# ---- merge everything into one dataset with ONE class list ----------------
# Any class containing these words becomes 'knife'; gun-like words become 'gun'. Others are dropped.
MAP = {"knife": "knife", "sword": "knife", "machete": "knife", "blade": "knife", "dagger": "knife",
       "gun": "gun", "pistol": "gun", "handgun": "gun", "rifle": "gun", "firearm": "gun", "weapon": "gun"}
CLASSES = ["gun", "knife"]

def new_id(name):
    for key, target in MAP.items():
        if key in name.lower():
            return CLASSES.index(target)
    return None

OUT = f"{WORK}/merged"
shutil.rmtree(OUT, ignore_errors=True)
for split in ("train", "valid", "test"):
    os.makedirs(f"{OUT}/{split}/images", exist_ok=True)
    os.makedirs(f"{OUT}/{split}/labels", exist_ok=True)

count = 0
for loc in downloaded:
    names = yaml.safe_load(open(f"{loc}/data.yaml"))["names"]
    names = list(names.values()) if isinstance(names, dict) else names
    print(loc, "classes:", names)
    for split in ("train", "valid", "test"):
        imgs = glob.glob(f"{loc}/{split}/images/*")
        if split == "train" and len(imgs) > MAX_TRAIN_IMAGES // len(downloaded):
            imgs = random.sample(imgs, MAX_TRAIN_IMAGES // len(downloaded))
        for img in imgs:
            lab = f"{loc}/{split}/labels/{os.path.splitext(os.path.basename(img))[0]}.txt"
            lines = []
            if os.path.exists(lab):
                for ln in open(lab).read().splitlines():
                    p = ln.split()
                    if len(p) < 5:
                        continue
                    nid = new_id(names[int(p[0])])
                    if nid is not None:
                        lines.append(" ".join([str(nid)] + p[1:]))
                if not lines:
                    continue                        # image had only classes we dropped
            stem = f"{count:06d}"; count += 1
            ext = os.path.splitext(img)[1]
            shutil.copy(img, f"{OUT}/{split}/images/{stem}{ext}")
            open(f"{OUT}/{split}/labels/{stem}.txt", "w").write("\n".join(lines))

# background images with NO labels: teaches the model that ceilings/rooms are not weapons
if os.path.isdir(BACKGROUNDS):
    for img in glob.glob(f"{BACKGROUNDS}/*"):
        stem = f"{count:06d}"; count += 1
        shutil.copy(img, f"{OUT}/train/images/{stem}{os.path.splitext(img)[1]}")
        open(f"{OUT}/train/labels/{stem}.txt", "w").close()

yaml.safe_dump({"path": OUT, "train": "train/images", "val": "valid/images", "test": "test/images",
                "names": {i: n for i, n in enumerate(CLASSES)}}, open(f"{OUT}/data.yaml", "w"))
print("Merged images:", count)

# ---- train ---------------------------------------------------------------
model = YOLO(START_FROM if os.path.exists(START_FROM) else "yolov8n.pt")
model.train(data=f"{OUT}/data.yaml", epochs=EPOCHS, imgsz=480, batch=8, patience=8, device="cpu", workers=2,
            hsv_h=0.02, hsv_s=0.6, hsv_v=0.4, degrees=10, scale=0.6, fliplr=0.5,
            mosaic=1.0, mixup=0.1, project=f"{WORK}/runs", name="weapon", exist_ok=True)

# ---- results for README / resume ----------------------------------------
best = YOLO(f"{WORK}/runs/weapon/weights/best.pt")
m = best.val(data=f"{OUT}/data.yaml", split="test", device="cpu")
print(f"\nRESULTS  precision={m.box.mp:.3f}  recall={m.box.mr:.3f}  mAP50={m.box.map50:.3f}  mAP50-95={m.box.map:.3f}")
shutil.copy(f"{WORK}/runs/weapon/weights/best.pt", "models/best_new.pt")
print("Saved models/best_new.pt  -> rename it to best.pt (keep a backup of the old one) and restart the app.")
