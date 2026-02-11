import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image

# -------------------------------
# Configuración de la página
# -------------------------------
st.set_page_config(
    page_title="CNN Sign Language Digits",
    layout="centered"
)

# -------------------------------
# Cargar modelo
# -------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("modeloSignos.h5")

model = load_model()

# Mostrar input shape (útil para debug en Streamlit Cloud logs)
st.write("🔎 Input shape del modelo:", model.input_shape)

# -------------------------------
# Preprocesamiento dinámico
# -------------------------------
def preprocess_image(image, model):
    img = np.array(image.convert("L"))
    img = cv2.resize(img, (28, 28))
    img = img / 255.0

    input_shape = model.input_shape

    # Caso 1: modelo Dense (784)
    if len(input_shape) == 2 and input_shape[1] == 784:
        img = img.reshape(1, 784)

    # Caso 2: CNN channels_first (1,28,28)
    elif len(input_shape) == 4 and input_shape[1] == 1:
        img = img.reshape(1, 1, 28, 28)

    # Caso 3: CNN channels_last (28,28,1)
    elif len(input_shape) == 4 and input_shape[-1] == 1:
        img = img.reshape(1, 28, 28, 1)

    else:
        st.error(f"❌ Forma de entrada no soportada: {input_shape}")
        st.stop()

    return img

# -------------------------------
# Interfaz
# -------------------------------
st.title("Reconocimiento de Dígitos – Lenguaje de Señas")
st.write("Sube una imagen (PNG o JPG) de un número del 0 al 9.")

uploaded_file = st.file_uploader(
    "Sube una imagen",
    type=["png", "jpg", "jpeg"]
)

# -------------------------------
# Predicción
# -------------------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file)

    st.subheader("Imagen subida")
    st.image(image, width=150)

    img_input = preprocess_image(image, model)

    prediction = model.predict(img_input)
    probs = prediction[0]
    predicted_class = int(np.argmax(probs))

    st.subheader("Predicción")
    st.success(f"Clase predicha: {predicted_class}")

    st.subheader("Probabilidades por clase")
    for i, p in enumerate(probs):
        st.write(f"Clase {i}: {p:.6f}")
