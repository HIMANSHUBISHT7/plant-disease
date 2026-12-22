"""Streamlit app: upload a leaf photo, get one of three diseases or "not sure". The logic is in classifier.py."""

import cv2
import numpy as np
import streamlit as st

from classifier import CLASSES, THRESHOLD, classify

st.set_page_config(page_title="Plant disease detector", page_icon="🌿")
st.title("Plant disease detector")
st.write("Upload a photo of a single leaf. The model knows three diseases (corn common rust, potato early blight, "
         "tomato bacterial spot) and says **not sure** when a photo does not clearly look like one of them.")

upload = st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png"])
if upload is not None:
    image = cv2.imdecode(np.frombuffer(upload.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("That file could not be read as a picture. Try a JPG or PNG.")
    else:
        st.image(image, channels="BGR", caption="Your photo", width=320)
        name, probs = classify(image)
        if name:
            st.success(f"Looks like **{name.lower()}** ({probs.max():.0%} sure).")
        else:
            st.warning("**Not sure.** This does not clearly look like one of the three diseases. It may be a healthy "
                       "leaf, another disease, or not a leaf at all.")
        for label, p in zip(CLASSES, probs):
            st.progress(float(p), text=f"{label}: {p:.1%}")
st.caption(f"Trained on lab photos, so photos taken in a field are harder: see MODEL_CARD.md for measured accuracy. "
           f"It answers only above {THRESHOLD:.0%} confidence. A student project, not advice for treating crops.")
