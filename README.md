# Plant Disease Detection

A Streamlit app that classifies a leaf photo with a trained Keras model into one of three classes:
tomato bacterial spot, potato early blight, or corn common rust.

**Tech:** Python, TensorFlow/Keras, OpenCV, Streamlit. The training notebook is
`Plant_Disease_Detection.ipynb`; sample images are in `images/`.

## Run
Needs **Python 3.11** (the pinned TensorFlow does not install on newer versions).
```bash
pip install -r requirements.txt
streamlit run main.py
```
Test against the sample images with `pip install pytest && pytest`.

## Known limitations
- Only three classes: any other leaf (or any other photo) is still labelled as one of them.
- Accepts `.jpg` only.
- The test covers only the three sample images, so it is not a measure of accuracy.
