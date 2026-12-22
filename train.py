"""Trains the leaf classifier on the PlantVillage photos in data/ (see fetch_data.py).

    python train.py [--out DIR] [--conv 32:3,16:2] [--hidden 8]

Writes plant_disease_model.h5, docs/weights.bin and docs/model.json (class names, layer sizes and the confidence
below which the answer is "not sure") into DIR (default: here). Four classes: the three diseases and "Other"
(healthy leaves, other diseases and other crops), so the model can learn to refuse.

Validation photos are whole leaves held out of training (several photos often show the same leaf, and
mixing them between training and test inflates accuracy). The "not sure" confidence is picked on them.
"""

import argparse
import json
import os
import random
import re
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from fetch_data import DATA, KNOWN

CLASSES = ["Corn: common rust", "Potato: early blight", "Tomato: bacterial spot", "Other"]
OTHER, SIZE, SEED, VALIDATION = 3, 256, 7, 0.15


def photos(split):
    """[(path, class index, leaf)] for every downloaded photo of a split.

    The leaf is the dataset's own id for the physical leaf. Its map does not cover every class (not corn common
    rust), so a photo missing from it joins the leaf of the photos with nearby file numbers: photos of one leaf
    are numbered one after another (a gap of 5 or less groups 94% of the leaves the map does cover)."""
    leaf_map, found, unmapped = json.loads((DATA / "leaf-map.json").read_text()), [], []
    for path in sorted(p for p in (DATA / "plantvillage" / split).rglob("*") if p.suffix.lower() == ".jpg"):
        label, key = path.parent.name, path.stem.split("___")[-1].lower()
        cls = KNOWN.index(label) if label in KNOWN else OTHER
        if key in leaf_map:
            entries = leaf_map[key]
            found.append((path, cls, next((e for e in entries if e.startswith(label + ":::")), entries[0])))
        else:
            code, number = re.fullmatch(r"(.*?) ?(\d+)(?: copy.*)?", key).groups()
            unmapped.append((label, code, int(number), path, cls))
    run = None
    for label, code, number, path, cls in sorted(unmapped, key=lambda u: u[:3]):
        if run is None or run[:2] != (label, code) or number - run[3] > 5:
            run = [label, code, number, number]
        run[3] = number
        found.append((path, cls, f"{label}:{code}:{run[2]}"))
    return sorted(found)


def split_by_leaf(found):
    leaves = sorted({leaf for _, _, leaf in found})
    random.Random(SEED).shuffle(leaves)
    held_out = set(leaves[:int(len(leaves) * VALIDATION)])
    return [p for p in found if p[2] not in held_out], [p for p in found if p[2] in held_out]


def dataset(found, training, shuffle=None):
    paths = tf.constant([str(p) for p, _, _ in found])
    labels = tf.constant([c for _, c, _ in found])
    augment = keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.1, fill_mode="reflect"),
        layers.RandomZoom((-0.25, 0.15), fill_mode="reflect"), layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
        layers.RandomContrast(0.2)])

    def load(path, label):
        image = tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(path), channels=3), (SIZE, SIZE)) / 255.0
        if training:
            image = augment(image[None], training=True)[0]
            image = tf.image.random_saturation(tf.image.random_brightness(image, 0.15), 0.6, 1.4)
            image = tf.clip_by_value(tf.image.random_hue(image, 0.03), 0.0, 1.0)
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training if shuffle is None else shuffle:
        ds = ds.shuffle(len(found), seed=SEED, reshuffle_each_iteration=True)
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(2)


def build(conv, hidden):
    """Convolution, batch normalisation, ReLU, pooling (twice), then the same for a dense layer.
    Batch normalisation makes this tiny network train in a fraction of the epochs; folded_weights() merges
    it back into the layers before export, so the page runs plain convolutions."""
    model = keras.Sequential([layers.Input((SIZE, SIZE, 3))])
    for filters, pool in conv:
        model.add(layers.Conv2D(filters, 3, padding="same", use_bias=False))
        model.add(layers.BatchNormalization())
        model.add(layers.Activation("relu"))
        model.add(layers.MaxPooling2D(pool))
    model.add(layers.Flatten())
    model.add(layers.Dense(hidden, use_bias=False))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dense(len(CLASSES), activation="softmax"))
    model.compile(loss="sparse_categorical_crossentropy", optimizer=keras.optimizers.Adam(1e-3), metrics=["accuracy"])
    return model


def folded_weights(model):
    """Every layer's kernel and bias, with each batch normalisation merged into the layer before it:
    y = gamma * (kernel x - mean) / sqrt(var + eps) + beta  is  (kernel * s) x + (beta - mean * s)."""
    arrays, last = [], None
    for layer in model.layers:
        if isinstance(layer, (layers.Conv2D, layers.Dense)):
            if last is not None:
                arrays += last
            kernel, *bias = layer.get_weights()
            last = [kernel, bias[0] if bias else np.zeros(kernel.shape[-1], "float32")]
        elif isinstance(layer, layers.BatchNormalization):
            gamma, beta, mean, var = layer.get_weights()
            scale = gamma / np.sqrt(var + layer.epsilon)
            last = [last[0] * scale, beta + (last[1] - mean) * scale]
    return arrays + last


def recalibrate(model, clean):
    """Re-estimate every batch normalisation's mean and variance on un-augmented photos. Training saw bent, zoomed,
    recoloured photos, so the statistics it kept differ from those of the plain photos the model is used on
    (validation accuracy jumped around from epoch to epoch because of it). The weights do not change."""
    batch_norms = [layer for layer in model.layers if isinstance(layer, layers.BatchNormalization)]
    for layer in batch_norms:
        layer.momentum = 0.9
    for images, _ in clean:
        model(images, training=True)


def pick_threshold(probabilities, labels):
    """The confidence that best separates 'a disease it knows, answered right' from 'anything else, answered':
    maximises (share of known-disease photos answered correctly) - (share of other photos answered at all)."""
    known = labels != OTHER
    best, best_score = 0.5, -1.0
    for t in np.arange(0.30, 0.995, 0.005):
        answered = (probabilities.argmax(1) != OTHER) & (probabilities.max(1) >= t)
        score = (answered & known & (probabilities.argmax(1) == labels)).sum() / known.sum() - (answered & ~known).sum() / (~known).sum()
        if score > best_score:
            best, best_score = float(round(t, 3)), score
    return best, best_score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=".")
    parser.add_argument("--conv", default="32:3,16:2")
    parser.add_argument("--hidden", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--resume", help="a plant_disease_model.h5 saved by an earlier (interrupted) run: skip training")
    args = parser.parse_args()
    conv = [tuple(int(v) for v in part.split(":")) for part in args.conv.split(",")]
    keras.utils.set_random_seed(SEED)

    train, validation = split_by_leaf(photos("train"))
    print(f"{len(train)} training photos, {len(validation)} validation photos (whole leaves held out)", flush=True)
    out = Path(args.out)
    (out / "docs").mkdir(parents=True, exist_ok=True)
    val_ds = dataset(validation, False)
    if args.resume:
        model = keras.models.load_model(args.resume)
    else:
        model = build(conv, args.hidden)
        model.summary()
        model.fit(dataset(train, True), validation_data=val_ds, epochs=args.epochs, verbose=2, callbacks=[
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(str(out / "plant_disease_model.h5"), monitor="val_loss", save_best_only=True)])  # survives an interrupted run
    labels = np.array([c for _, c, _ in validation])
    print(f"validation accuracy (4 classes) before recalibration {np.mean(model.predict(val_ds, verbose=0).argmax(1) == labels):.3f}")
    recalibrate(model, dataset(train, False, shuffle=True))  # shuffled: a batch of one class gives skewed statistics
    probabilities = model.predict(val_ds, verbose=0)
    threshold, score = pick_threshold(probabilities, labels)
    print(f"validation accuracy (4 classes) {np.mean(probabilities.argmax(1) == labels):.3f}; "
          f"'not sure' below {threshold} (score {score:.3f})")

    model.save(out / "plant_disease_model.h5")
    np.concatenate([w.ravel() for w in folded_weights(model)]).astype("<f4").tofile(out / "docs" / "weights.bin")
    spec = {"classes": CLASSES, "other": OTHER, "size": SIZE, "conv": conv, "hidden": args.hidden, "threshold": threshold}
    (out / "docs" / "model.json").write_text(json.dumps(spec, indent=1) + "\n")


if __name__ == "__main__":
    main()
