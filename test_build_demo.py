from pathlib import Path

import numpy as np

from build_demo import weights
from classifier import model


def test_published_weights_match_the_model():
    published = np.fromfile(Path(__file__).parent / "docs" / "weights.bin", dtype="<f4")
    assert np.array_equal(published, weights())
    # docs/index.html slices the file assuming exactly these shapes
    assert [w.shape for w in model.get_weights()] == [
        (3, 3, 3, 32), (32,), (3, 3, 32, 16), (16,), (28224, 8), (8,), (8, 3), (3,)]
