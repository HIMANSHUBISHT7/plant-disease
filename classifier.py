"""Loads the model and answers for photos. docs/model.json holds the classes and the "not sure" confidence."""

import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
from keras.models import load_model

HERE = Path(__file__).parent
SPEC = json.loads((HERE / "docs" / "model.json").read_text())
CLASSES, OTHER, THRESHOLD, SIZE = SPEC["classes"], SPEC["other"], SPEC["threshold"], SPEC["size"]
model = load_model(str(HERE / "plant_disease_model.h5"), compile=False)


def prepare(bgr_image):
    """256 x 256 RGB scaled to 0-1, the same steps as prepare() in docs/predict.js."""
    return cv2.cvtColor(cv2.resize(bgr_image, (SIZE, SIZE)), cv2.COLOR_BGR2RGB).astype("float32") / 255.0


def probabilities(bgr_images):
    """One row of class probabilities per image, as read by OpenCV."""
    return model.predict(np.stack([prepare(i) for i in bgr_images]), verbose=0)


def decide(probs):
    """Index of the disease the model names, or None for "not sure": it must pick a disease, not
    "Other", with at least THRESHOLD confidence."""
    best = int(np.argmax(probs))
    return None if best == OTHER or probs[best] < THRESHOLD else best


def classify(bgr_image):
    """-> (class name or None for "not sure", the class probabilities)."""
    probs = probabilities([bgr_image])[0]
    best = decide(probs)
    return (None if best is None else CLASSES[best]), probs
