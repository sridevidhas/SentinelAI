# Model files

The trained weights are not part of the source code. Put them here:

| File | Used for |
|------|----------|
| `best.pt` | YOLO weapon detector (Ultralytics) |
| `best_violence_model.keras` | CNN-LSTM violence classifier (input: 40 frames of 96x96x3) |

Or point to them from anywhere with `WEAPON_MODEL_PATH` / `VIOLENCE_MODEL_PATH` in `.env`.
Relative paths are resolved from the project root.
