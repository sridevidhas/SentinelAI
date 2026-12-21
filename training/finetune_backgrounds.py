"""Short fine-tune (about 4 epochs, ~1 hour) so the model learns your room/ceiling is NOT a weapon.
Run after capture_backgrounds.py:   python finetune_backgrounds.py
Saves models\\best_new.pt  (your current best.pt is not touched)."""
import glob, os, random, shutil
import yaml
from ultralytics import YOLO
from ultralytics.utils.torch_utils import strip_optimizer

random.seed(1)
WORK = os.path.abspath("training_work")
SRC = f"{WORK}/merged"
OUT = f"{WORK}/finetune"
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(f"{OUT}/train/images"); os.makedirs(f"{OUT}/train/labels")

# 1) 700 real weapon images (so it does not forget weapons)
imgs = glob.glob(f"{SRC}/train/images/*")
for img in random.sample(imgs, min(700, len(imgs))):
    stem = os.path.splitext(os.path.basename(img))[0]
    shutil.copy(img, f"{OUT}/train/images/")
    shutil.copy(f"{SRC}/train/labels/{stem}.txt", f"{OUT}/train/labels/")

# 2) your 'no weapon' photos, each used 3 times (empty label = nothing to detect)
bgs = glob.glob("backgrounds/*")
if not bgs:
    raise SystemExit("No photos in 'backgrounds'. Run capture_backgrounds.py first.")
for i, img in enumerate(bgs):
    for k in range(3):
        name = f"bg{i}_{k}"
        shutil.copy(img, f"{OUT}/train/images/{name}{os.path.splitext(img)[1]}")
        open(f"{OUT}/train/labels/{name}.txt", "w").close()

yaml.safe_dump({"path": OUT, "train": "train/images", "val": f"{SRC}/valid/images",
                "names": {0: "gun", 1: "knife"}}, open(f"{OUT}/data.yaml", "w"))

model = YOLO("models/best.pt")
model.train(data=f"{OUT}/data.yaml", epochs=4, imgsz=480, batch=8, device="cpu", workers=2,
            freeze=10, lr0=0.002, warmup_epochs=0, val=False, project=f"{WORK}/runs", name="finetune", exist_ok=True)
best = f"{WORK}/runs/finetune/weights/last.pt"
strip_optimizer(best)
shutil.copy(best, "models/best_new.pt")
print("Saved models/best_new.pt. Rename best.pt -> best_old2.pt, then best_new.pt -> best.pt, restart the server.")
