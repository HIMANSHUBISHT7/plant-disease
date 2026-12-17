"""Writes the web demo's files: the model weights and three sample leaves.

Run after replacing the model:  python build_demo.py
"""

import shutil
from pathlib import Path

import numpy as np

from classifier import model

ROOT = Path(__file__).parent
SAMPLES = {"corn": "RS_Rust", "potato": "Early.B", "tomato": "BS_Lab"}


def weights():
    """All weights as one little-endian float32 array, in the order docs/index.html reads them."""
    return np.concatenate([w.ravel() for w in model.get_weights()]).astype("<f4")


if __name__ == "__main__":
    (ROOT / "docs" / "samples").mkdir(parents=True, exist_ok=True)
    weights().tofile(ROOT / "docs" / "weights.bin")
    for name, marker in SAMPLES.items():
        [source] = [p for p in (ROOT / "images").iterdir() if marker in p.name]
        shutil.copy(source, ROOT / "docs" / "samples" / f"{name}.jpg")
