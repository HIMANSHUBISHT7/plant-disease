# Plant Disease Detection

A small neural network that looks at one leaf photo and answers **corn common rust**, **potato early blight**,
**tomato bacterial spot** or **not sure**.

**[Try the live demo](https://himanshubisht7.github.io/plant-disease/)**. It runs in your browser, so the photo is not uploaded.

![tests](https://github.com/HIMANSHUBISHT7/plant-disease/actions/workflows/ci.yml/badge.svg)

## How well does it work?
Measured on photos it never saw ([full results and limits](MODEL_CARD.md)):

| Photos | Model answers | Right when it answers |
|---|---|---|
| Lab photos of the three diseases (817) | 96% | **100%** |
| **Field photos** of the three diseases (339) | 30% | **38%**, not better than guessing one of three |
| Other leaves in the lab (1,392) | wrongly names a disease for 6-8% | |
| Other plants in the field (2,219) | wrongly names a disease for 16-27% | |

**Honest summary:** it is reliable on plain-background lab photos like the ones it learnt from, and not useful on photos
taken outdoors. On those it mostly says "not sure", which is the right reaction, but it still names a disease for a
fifth of field photos of other leaves. Do not use it to decide how to treat a crop.

## What changed from the first version
The first model (still in `Plant_Disease_Detection.ipynb` and `legacy/`) was trained on 900 PlantVillage photos and
scored 99.4% on a random split of them. Problems found and fixed:
- **Test photos too close to the training photos.** PlantVillage has several photos of every leaf; a random split puts
  them on both sides. The new test is the dataset's official split, which keeps whole leaves apart, plus a second
  test on field photos from a different dataset (PlantDoc). On those the first model is right on 32% of photos,
  which is chance.
- **It always named a disease**, even for a healthy leaf, another crop or a non-leaf photo. Now it can say "not sure":
  a fourth class "Other" (healthy leaves, other diseases and other crops) plus a confidence cut-off chosen on leaves
  held out of training.
- **Training**: 7,000 photos instead of 900, augmentation (flips, rotation, zoom, colour), batch normalisation (merged
  into the weights before export, so the web page needs no extra code), and a recalibration pass that raised
  validation accuracy from 90% to 94%.
- The web page runs the same network in plain JavaScript; a test checks it against Keras on the same pictures.

## Run
Needs **Python 3.11** (the pinned TensorFlow does not install on newer versions).
```bash
pip install -r requirements.txt
streamlit run main.py
```
Test: `pip install pytest && pytest` (the page check needs Node.js).

Reproduce the model and the numbers (a 2.2 GB download, about an hour of training on a CPU):
```bash
python fetch_data.py && python fetch_data.py --plantdoc
python train.py --hidden 16     # writes plant_disease_model.h5, docs/weights.bin, docs/model.json
python evaluate.py              # writes eval_results.json, docs/results.json, MODEL_CARD.md
```

| File | What it is |
|---|---|
| `classifier.py` | loads the model; `classify()` gives a name or "not sure" |
| `main.py` | Streamlit app |
| `train.py`, `fetch_data.py`, `evaluate.py` | data, training, the measurements |
| `docs/` | the web demo: `predict.js` is the network in JavaScript, `model.json` and `weights.bin` the model |

## Limits
- Three diseases of three crops. Healthy leaves are not a class: "not sure" can mean healthy.
- Learnt from lab photos, so field photos are out of reach (see above). The next step would be to train on field photos
  (PlantDoc has a training split) or start from a pretrained image model.
- Not advice for treating crops.
