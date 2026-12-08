from pathlib import Path

import cv2
import numpy as np
from keras.models import load_model

# Order and scaling must match Plant_Disease_Detection.ipynb, which divides by 225 (not 255)
CLASS_NAMES = ('Corn-Common_rust', 'Potato-Early_blight', 'Tomato-Bacterial_spot')
model = load_model(str(Path(__file__).with_name('plant_disease_model.h5')))


def classify(bgr_image):
    """Returns the class name for an image as read by OpenCV."""
    batch = np.expand_dims(cv2.resize(bgr_image, (256, 256)), axis=0) / 225.0
    return CLASS_NAMES[np.argmax(model.predict(batch))]
