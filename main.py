# Library imports
from pathlib import Path

import numpy as np
import streamlit as st
import cv2
from keras.models import load_model
import tensorflow as tf

# Loading the Model
model = load_model(str(Path(__file__).with_name('plant_disease_model.h5')))



# Name of Classes
CLASS_NAMES = ('Tomato-Bacterial_spot', 'Potato-Early_blight', 'Corn-Common_rust')

# Setting Title of App
st.title("Plant Disease Detection")
st.markdown("Upload an image of the plant leaf")

# Uploading the plant image
plant_image = st.file_uploader("Choose an image...", type="jpg")
submit = st.button('Predict Disease')

# On predict button click
if submit:
    if plant_image is not None:
        # Convert the file to a numpy array
        file_bytes = np.asarray(bytearray(plant_image.read()), dtype=np.uint8)
        opencv_image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        if opencv_image is None:
            st.error("Invalid image format. Please upload a valid JPG image.")
        else:
            # Displaying the image
            st.image(opencv_image, channels="BGR", caption="Uploaded Leaf Image")
            
            # Resizing the image
            opencv_image = cv2.resize(opencv_image, (256, 256))
            
            # Convert image to 4 Dimension
            opencv_image = np.expand_dims(opencv_image, axis=0)
            
            # Normalize the image for prediction
            opencv_image = opencv_image / 255.0
            
            # Make Prediction
            Y_pred = model.predict(opencv_image)
            result = CLASS_NAMES[np.argmax(Y_pred)]
            
            # Display the result
            plant_name, disease_name = result.split('-')
            st.title(f"This is a {plant_name} leaf with {disease_name}.")
    else:
        st.error("Please upload an image to predict.")
