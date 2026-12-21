"""Times both models on this computer and lists what the weapon model can detect."""
import time

import numpy as np
from django.conf import settings
from django.core.management.base import BaseCommand

from detection.services.detector import model_registry


class Command(BaseCommand):
    help = "Print weapon class names and per-frame speed of both models."

    def handle(self, *args, **opts):
        cfg = settings.DETECTION
        model_registry.preload()
        names = getattr(model_registry._weapon, "names", {})
        self.stdout.write(f"WEAPON CLASSES: {names}")
        frame = (np.random.rand(480, 640, 3) * 255).astype("uint8")
        for _ in range(2):
            model_registry.detect_weapons(frame, cfg["WEAPON_CONF_THRESHOLD"])
        t = time.perf_counter()
        for _ in range(5):
            model_registry.detect_weapons(frame, cfg["WEAPON_CONF_THRESHOLD"])
        w = (time.perf_counter() - t) / 5
        import os
        model = model_registry._violence
        self.stdout.write(f"CPU cores: {os.cpu_count()}")
        try:
            self.stdout.write(f"VIOLENCE model: {model.count_params():,} params, input {model.input_shape}")
        except Exception as exc:  # noqa: BLE001
            self.stdout.write(f"model info failed: {exc}")
        self.stdout.write(f"WEAPON  : {w*1000:.0f} ms per frame")
        batch = np.random.rand(1, cfg["VIOLENCE_SEQUENCE_LENGTH"], cfg["VIOLENCE_IMG_SIZE"], cfg["VIOLENCE_IMG_SIZE"], 3).astype("float32")
        t = time.perf_counter()
        model(batch, training=False)
        self.stdout.write(f"VIOLENCE direct call (1st): {time.perf_counter()-t:.1f} s")
        t = time.perf_counter()
        model(batch, training=False)
        self.stdout.write(f"VIOLENCE direct call (2nd): {time.perf_counter()-t:.1f} s")
