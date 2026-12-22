"""Measures the old and the new model on photos neither was trained on, and writes eval_results.json,
docs/results.json (the table on the web page) and MODEL_CARD.md.

    python evaluate.py

Needs data/ from fetch_data.py (PlantVillage) and fetch_data.py --plantdoc (field photos), and the old model in legacy/.

Four kinds of photos, each with a known right answer:
* lab photos of the three diseases (the official PlantVillage test split: whole leaves the model never saw)
* lab photos of other leaves: healthy leaves, other diseases, other crops (the right answer is "not sure")
* field photos of the three diseases (PlantDoc: taken outdoors, cluttered, a different camera)
* field photos of other plants (the right answer is "not sure")
"""

import json
import math
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
from keras.models import load_model

import classifier
from fetch_data import DATA, KNOWN

RESULTS, SITE, CARD = Path("eval_results.json"), Path("docs/results.json"), Path("MODEL_CARD.md")
FIELD_KNOWN = {"Corn rust leaf": 0, "Potato leaf early blight": 1, "Tomato leaf bacterial spot": 2}
CROPS = ("Corn", "Potato", "Tomato")
THRESHOLDS = (0.5, 0.7, 0.9)


def photo_sets():
    """name -> [(path, true class or None for 'not one of the three')]"""
    sets = {name: [] for name in ("lab_known", "lab_near", "lab_far", "field_known", "field_near", "field_far")}
    for path in sorted(p for p in (DATA / "plantvillage" / "test").rglob("*") if p.suffix.lower() == ".jpg"):
        label = path.parent.name
        if label in KNOWN:
            sets["lab_known"].append((path, KNOWN.index(label)))
        else:
            sets["lab_near" if label.startswith(CROPS) else "lab_far"].append((path, None))
    for path in sorted((DATA / "plantdoc").rglob("*.jpg")):
        label = path.parent.name
        if label in FIELD_KNOWN:
            sets["field_known"].append((path, FIELD_KNOWN[label]))
        else:
            sets["field_near" if label.startswith(CROPS) else "field_far"].append((path, None))
    return sets


def read(paths):
    """Photos as OpenCV reads them, already resized to 256 x 256 (both models resize first thing, so nothing changes;
    field photos are several megapixels and would not fit in memory)."""
    images = [cv2.imread(str(p)) for p in paths]
    assert all(i is not None for i in images), "an unreadable photo"
    return [cv2.resize(i, (256, 256)) for i in images]


def wilson(k, n, z=1.96):
    """95% interval of a share k/n."""
    if n == 0:
        return [0.0, 0.0]
    p, d = k / n, 1 + z * z / n
    centre, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(centre - half, 3), round(centre + half, 3)]


def old_probabilities(model, images):
    """The first model: BGR, resized, divided by 225 (as it was trained), three classes, always answers."""
    return np.concatenate([model.predict(np.stack(images[i:i + 64]).astype("float32") / 225.0, verbose=0)
                           for i in range(0, len(images), 64)])


def new_probabilities(images):
    return np.concatenate([classifier.probabilities(images[i:i + 64]) for i in range(0, len(images), 64)])


def summarise(true, answers):
    """true: class or None per photo; answers: class or None ('not sure') per photo."""
    n = len(true)
    if all(t is None for t in true):
        wrong = sum(a is not None for a in answers)
        return {"n": n, "names_a_disease": round(wrong / n, 3), "names_a_disease_ci": wilson(wrong, n)}
    answered = [(t, a) for t, a in zip(true, answers) if a is not None]
    right = sum(t == a for t, a in answered)
    overall = sum(t == a for t, a in zip(true, answers))
    return {"n": n, "answers": round(len(answered) / n, 3), "right_when_answers": round(right / max(1, len(answered)), 3),
            "right_when_answers_ci": wilson(right, len(answered)), "right_overall": round(overall / n, 3),
            "right_overall_ci": wilson(overall, n)}


def decide_at(probs, threshold):
    best = probs.argmax(1)
    return [None if b == classifier.OTHER or p[b] < threshold else int(b) for b, p in zip(best, probs)]


def confusion(true, answers, size=3):
    table = np.zeros((size, size + 1), int)   # last column: "not sure"
    for t, a in zip(true, answers):
        table[t, size if a is None else a] += 1
    return table.tolist()


def evaluate():
    import train
    sets, old = photo_sets(), load_model("legacy/plant_disease_model_v1.h5", compile=False)
    kept, held = (len(x) for x in train.split_by_leaf(train.photos("train")))
    results = {"threshold": classifier.THRESHOLD, "training": {"train": kept, "validation": held},
               "sets": {}, "old": {}, "confusion": {}, "by_threshold": {}}
    for name, items in sets.items():
        images, true = read([p for p, _ in items]), [t for _, t in items]
        new_probs = new_probabilities(images)
        answers = decide_at(new_probs, classifier.THRESHOLD)
        results["sets"][name] = summarise(true, answers)
        results["old"][name] = summarise(true, [int(i) for i in old_probabilities(old, images).argmax(1)])
        results["by_threshold"][name] = {str(t): summarise(true, decide_at(new_probs, t)) for t in THRESHOLDS}
        if name.endswith("known"):
            results["confusion"][name] = confusion(true, answers)
            per_class = {}
            for c in range(3):
                idx = [i for i, t in enumerate(true) if t == c]
                per_class[classifier.CLASSES[c]] = summarise([true[i] for i in idx], [answers[i] for i in idx])
            results["sets"][name]["per_class"] = per_class
        print(name, results["sets"][name]["n"], {k: v for k, v in results["sets"][name].items() if k in ("answers", "right_when_answers", "names_a_disease")},
              "| old:", {k: v for k, v in results["old"][name].items() if k in ("right_overall", "names_a_disease")}, flush=True)
    return results


def card(r):
    pct = lambda x: f"{x * 100:.0f}%"
    ci = lambda v, key: f"{pct(v[key + '_ci'][0])}–{pct(v[key + '_ci'][1])}"
    s, o = r["sets"], r["old"]
    lines = []
    for key, title in (("lab_known", "Lab photos of the three diseases"), ("field_known", "Field photos of the three diseases")):
        v, w = s[key], o[key]
        lines.append(f"| {title} | {v['n']} | {pct(v['answers'])} | {pct(v['right_when_answers'])} ({ci(v, 'right_when_answers')}) "
                     f"| {pct(v['right_overall'])} | {pct(w['right_overall'])} |")
    refuse = []
    for key, title in (("lab_near", "Lab photos of other leaves of the same crops"), ("lab_far", "Lab photos of other crops"),
                       ("field_near", "Field photos of the same crops, other conditions"), ("field_far", "Field photos of other plants")):
        v = s[key]
        refuse.append(f"| {title} | {v['n']} | {pct(v['names_a_disease'])} ({ci(v, 'names_a_disease')}) | {pct(o[key]['names_a_disease'])} |")
    kept, held = r["training"]["train"], r["training"]["validation"]
    low, high = s["field_known"]["right_when_answers_ci"]
    guess = ", which cannot be told apart from guessing one of three (33%)" if low <= 1 / 3 <= high else ""
    names = list(classifier.CLASSES[:3]) + ["not sure"]
    matrices = ""
    for key, title in (("lab_known", "Lab photos"), ("field_known", "Field photos")):
        matrices += f"\n**{title}** (rows: the right answer, columns: the model's answer)\n\n| | " + " | ".join(names) + " |\n|---|---|---|---|---|\n"
        matrices += "\n".join(f"| {names[i]} | " + " | ".join(str(x) for x in row) + " |" for i, row in enumerate(r["confusion"][key])) + "\n"
    sweep = "\n".join(
        f"| {t} | " + " | ".join(
            f"{pct(r['by_threshold'][k][t]['answers'])} / {pct(r['by_threshold'][k][t]['right_when_answers'])}" for k in ("lab_known", "field_known"))
        + " | " + " | ".join(pct(r['by_threshold'][k][t]['names_a_disease']) for k in ("lab_near", "lab_far", "field_near", "field_far")) + " |"
        for t in ("0.5", "0.7", "0.9"))
    return f"""# Model card: plant leaf disease detector

_Generated by `python evaluate.py`; do not edit by hand._

## What it does
Looks at one photo and answers **corn common rust**, **potato early blight**, **tomato bacterial spot** or
**not sure**. It is a small convolutional network (two convolution layers, 231,000 weights) trained on
PlantVillage photos. It says "not sure" when it picks "Other" (a fourth class trained on healthy leaves, other
diseases and other crops) or when its confidence is below {r['threshold']}. That cut-off was chosen on leaves held out of training.

## Data
- **Training and lab test:** PlantVillage (Hughes & Salathé, CC BY-SA 3.0): leaves photographed on a plain background
  in a lab. The test photos are the dataset's official test split, which keeps photos of the same leaf on one side.
  The model trained on {kept:,} photos and was stopped using {held:,} photos of whole leaves held out of training.
- **Field test:** PlantDoc (Singh et al., CC BY 4.0): {s['field_known']['n']} photos of the three diseases and
  {s['field_near']['n'] + s['field_far']['n']:,} of other plants, taken outdoors by many cameras. Never used for training or tuning.
- Photos are downloaded by `fetch_data.py` and not stored in this repository.

## How well it works
Share of photos the model answers, how often that answer is right, and the old model (which always answers
with one of three names, so its "answers" column is always 100%):

| Photos of the three diseases | Photos | New model answers | Right when it answers (95% interval) | Right overall | Old model right |
|---|---|---|---|---|---|
{chr(10).join(lines)}

For photos that are **not** one of the three diseases the right answer is "not sure". The new model wrongly
names a disease this often; the old model always does:

| Other photos | Photos | New model names a disease (95% interval) | Old model names a disease |
|---|---|---|---|
{chr(10).join(refuse)}
{matrices}
Changing the "not sure" cut-off trades answers for caution. Each cell: share answered / right when answered;
the last four columns: share of other photos wrongly named.

| Cut-off | Lab photos | Field photos | Other lab (same crops) | Other lab (other crops) | Other field (same crops) | Other field (other plants) |
|---|---|---|---|---|---|---|
{sweep}

## What this means
- On lab photos like its training data it is reliable: it answers {pct(s['lab_known']['answers'])} of them and is right on
  {pct(s['lab_known']['right_when_answers'])} of its answers. That is the easy case and the usual headline number.
- On field photos it is not useful. It answers only {pct(s['field_known']['answers'])} of them and its answers are right
  {pct(s['field_known']['right_when_answers'])} of the time{guess}. A model trained on plain lab backgrounds has not learnt what a
  diseased leaf looks like in a garden. "Not sure" is the right reaction, and it is what it says most often, but it still
  names a disease for {pct(s['field_near']['names_a_disease'])} of field photos of the same crops that show something else.
  Do not use it to decide how to treat a crop.
- PlantVillage photos can be told apart by background alone, so a high lab score overstates real skill
  (Noyan 2022, "Uncovering bias in the PlantVillage dataset").
- Healthy leaves are not a class: "not sure" may mean healthy, another disease, or not a leaf.

## Limits
- Three diseases only, and only the crops corn, potato and tomato.
- The field photos are few, so those intervals are wide.
- Nothing was tuned on the field photos, so they are an honest test but not a target the model was fitted to.
- The first model's weights are kept in `legacy/` only for this comparison. It was trained on 900 PlantVillage photos
  that may include some of the lab test photos, so its lab score is flattered.
- Nobody has tested it on photos taken with a phone by a farmer; that needs field photos to train on, not only to test.
"""


def site(r):
    """The table on the web page."""
    titles = (("lab_known", "Lab photos of the three diseases"), ("field_known", "Field photos of the three diseases"),
              ("lab_near", "Lab photos of other leaves (right answer: not sure)"),
              ("field_near", "Field photos of other leaves (right answer: not sure)"),
              ("field_far", "Field photos of other plants (right answer: not sure)"))
    rows = [{"photos": title, **{k: v for k, v in r["sets"][key].items() if k in ("n", "answers", "right_when_answers", "names_a_disease")}}
            for key, title in titles]
    return {"rows": rows, "threshold": r["threshold"]}


def main():
    results = evaluate()
    RESULTS.write_text(json.dumps(results, indent=1) + "\n", encoding="utf-8")
    SITE.write_text(json.dumps(site(results), indent=1) + "\n", encoding="utf-8")
    CARD.write_text(card(results), encoding="utf-8")


if __name__ == "__main__":
    main()
