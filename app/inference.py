import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from preprocess import load_square, to_input

MODELS = Path(__file__).resolve().parent.parent / "models"


class Predictor:
    def __init__(self):
        self.session = ort.InferenceSession(str(MODELS / "thermal_resnet18.onnx"),
                                            providers=["CPUExecutionProvider"])
        self.threshold = json.loads((MODELS / "config.json").read_text())["threshold"]

    def __call__(self, source):
        "Return (score, label, image, heatmap overlay) for one foot."
        img = load_square(source)
        logit, cam = self.session.run(None, {"image": to_input(img).copy()})
        score = float(1 / (1 + np.exp(-logit[0])))
        label = "diabetic pattern" if score >= self.threshold else "control pattern"
        return score, label, img, self._overlay(img, cam[0])

    @staticmethod
    def _overlay(img, cam):
        cam = np.maximum(cam, 0)
        cam = cam / (cam.max() + 1e-8)
        big = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR),
                         dtype=float) / 255
        base = np.asarray(img, dtype=float)
        red = np.zeros_like(base)
        red[..., 0] = 255
        alpha = (0.6 * big * (base.sum(axis=2) > 30))[..., None]
        return Image.fromarray((base * (1 - alpha) + red * alpha).astype(np.uint8))
