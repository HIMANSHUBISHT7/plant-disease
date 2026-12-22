import base64
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

import classifier as c
import train

HERE = Path(__file__).parent
SAMPLES = {"corn": 0, "potato": 1, "tomato": 2}   # docs/samples/<name>.jpg and the class it shows


def sample(name):
    return cv2.imread(str(HERE / "docs" / "samples" / f"{name}.jpg"))


def test_sample_leaves_are_named_correctly():
    for name, index in SAMPLES.items():
        answer, probs = c.classify(sample(name))
        assert answer == c.CLASSES[index], (name, probs)


def test_decision_rule():
    t = c.THRESHOLD
    assert c.decide(np.array([t + 0.05, 0.0, 0.0, 0.0])) == 0
    assert c.decide(np.array([t - 0.05, 0.0, 0.0, 0.0])) is None          # not confident enough
    assert c.decide(np.array([0.0, 0.0, 0.0, 0.99])) is None               # "Other" is never an answer


def test_published_files_describe_the_model():
    spec = json.loads((HERE / "docs" / "model.json").read_text())
    assert spec == c.SPEC
    weights = np.fromfile(HERE / "docs" / "weights.bin", dtype="<f4")
    assert np.array_equal(weights, np.concatenate([w.ravel() for w in train.folded_weights(c.model)]).astype("<f4"))
    assert [layer.filters for layer in c.model.layers if layer.name.startswith("conv")] == [f for f, _ in spec["conv"]]
    assert c.model.output_shape == (None, len(spec["classes"])) and spec["classes"][spec["other"]] == "Other"


@pytest.mark.skipif(not shutil.which("node"), reason="node is needed to run the page's network")
def test_the_page_computes_what_keras_computes():
    rng = np.random.default_rng(0)
    pictures = [sample(n) for n in SAMPLES] + [rng.integers(0, 256, (s, t, 3), dtype=np.uint8) for s, t in ((256, 256), (97, 143), (400, 300))]
    sent = [{"rgba": base64.b64encode(cv2.cvtColor(p, cv2.COLOR_BGR2RGBA).tobytes()).decode(), "width": p.shape[1], "height": p.shape[0]}
            for p in pictures]
    out = subprocess.run(["node", "check_predict.js"], input=json.dumps(sent), capture_output=True, text=True, check=True)
    expected = c.probabilities(pictures)
    for got, want in zip(json.loads(out.stdout), expected):
        assert np.allclose(got["probabilities"], want, atol=1e-4)
        assert got["decision"] == c.decide(want)


def test_model_card_and_page_table_come_from_the_stored_results():
    import evaluate
    results = json.loads((HERE / "eval_results.json").read_text())
    assert results["threshold"] == c.THRESHOLD
    assert (HERE / "MODEL_CARD.md").read_text(encoding="utf-8") == evaluate.card(results)
    assert json.loads((HERE / "docs" / "results.json").read_text()) == evaluate.site(results)
