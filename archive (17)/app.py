import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from PIL import Image

# ------------------------------
# ⚙️ Configuration
# ------------------------------
st.set_page_config(page_title="Facial Emotion Recognition", page_icon="😊", layout="centered")

MODEL_PATH = "fer2013_cnn_model.h5"
IMG_SIZE = 48

# Emotion labels (7 classes)
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ------------------------------
# 🧠 Load Model
# ------------------------------
@st.cache_resource
def load_cnn_model():
    model = load_model(MODEL_PATH)
    return model

model = load_cnn_model()

# ------------------------------
# 🎨 App UI
# ------------------------------
st.title("😊 Facial Emotion Recognition App")
st.write("Upload a facial image to detect the emotion.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Display uploaded image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Convert image to grayscale and resize
    img = np.array(image.convert('L'))  # Convert to grayscale
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img_to_array(img)
    img = np.expand_dims(img, axis=0)
    img /= 255.0  # Normalize

    # Make prediction
    prediction = model.predict(img)
    emotion_index = np.argmax(prediction)
    emotion = emotion_labels[emotion_index]
    confidence = np.max(prediction) * 100

    # Display results
    st.markdown("### 🧠 Prediction Result")
    st.success(f"**Emotion:** {emotion}")
    st.write(f"**Confidence:** {confidence:.2f}%")

    # Optional: Show probabilities for all classes
    st.bar_chart(prediction[0])

else:
    st.info("Please upload an image to start emotion detection.")
