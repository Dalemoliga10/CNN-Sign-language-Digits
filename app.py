import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="CNN Sign Language Digits",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("modeloSignos.h5")

model = load_model()

st.write("🔎 Input shape del modelo:", model.input_shape)

def preprocess_image(image):
    img = image.convert("RGB")
    img = img.resize((100, 100))
    img = np.array(img) / 255.0
    img = img.reshape(1, 100, 100, 3)
    return img

st.title("Reconocimiento de Dígitos – Lenguaje de Señas")
st.write("Sube una imagen RGB de 100×100")

uploaded_file = st.file_uploader(
    "Sube una imagen",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.subheader("Imagen subida")
    st.image(image, width=200)

    img_input = preprocess_image(image)

    prediction = model.predict(img_input)
    probs = prediction[0]
    predicted_class = int(np.argmax(probs))

    st.subheader("Predicción")
    st.success(f"Clase predicha: {predicted_class}")

    st.subheader("Probabilidades por clase")
    for i, p in enumerate(probs):
        st.write(f"Clase {i}: {p:.6f}")
