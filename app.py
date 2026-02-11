import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Prueba Streamlit - Sign Language Digits",
    layout="centered"
)

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("modeloSignos.h5")

model = load_model()

def reshape_img(image):
    # Convertir a escala de grises
    img = np.array(image.convert("L"))

    # Redimensionar a 28x28
    img = cv2.resize(img, (28, 28))

    # Normalizar
    img = img / 255.0

    # Si tu dataset es fondo negro / número blanco, comenta la siguiente línea
    # img = 1 - img

    # CNN espera: (batch, height, width, channels)
    img_cnn = img.reshape(1, 28, 28, 1)

    return img, img_cnn

st.title("Reconocimiento de dígitos en Lenguaje de Señas")
st.write("Sube una imagen (PNG o JPG) de un número del 0 al 9.")

uploaded_file = st.file_uploader(
    "Sube una imagen",
    type=["png", "jpg", "jpeg"]
)


if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.subheader("Imagen subida")
    st.image(image, width=150)

    img_28, img_cnn = reshape_img(image)

    prediction = model.predict(img_cnn)
    probs = prediction[0]
    predicted_class = int(np.argmax(probs))

    st.subheader("Predicción")
    st.success(f"Clase predicha: {predicted_class}")

    st.subheader("Probabilidades por clase")
    for i, p in enumerate(probs):
        st.write(f"Clase {i}: {p:.6f}")
