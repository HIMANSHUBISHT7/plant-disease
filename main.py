# Library imports
import cv2
import numpy as np
import streamlit as st

from classifier import classify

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
            
            result = classify(opencv_image)
            
            # Display the result
            plant_name, disease_name = result.split('-')
            st.title(f"This is a {plant_name} leaf with {disease_name}.")
    else:
        st.error("Please upload an image to predict.")
