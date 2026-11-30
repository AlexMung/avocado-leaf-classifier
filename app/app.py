
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

# Permitir importar predict.py desde la carpeta app
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from predict import load_classifier, predict_image

# ==========================================
# CONFIGURACIÓN DE LA PÁGINA
# ==========================================

st.set_page_config(
    page_title="Avocado Leaf Classifier",
    page_icon="🌿",
    layout="centered"
)

# ==========================================
# CARGAR MODELO UNA SOLA VEZ
# ==========================================

@st.cache_resource
def get_model():
    return load_classifier()


# ==========================================
# INTERFAZ
# ==========================================

st.title("🌿 Avocado Leaf Classifier")

st.write(
    "Sistema de clasificación de hojas de aguacate "
    "mediante Deep Learning y MobileNetV2."
)

st.divider()

st.subheader("Clasificación de imágenes")

st.write(
    "Carga una fotografía de una hoja de aguacate "
    "para identificar si presenta características "
    "visuales de una hoja sana o afectada."
)

uploaded_file = st.file_uploader(
    "Selecciona una imagen",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
    image,
    caption="Imagen seleccionada",
    use_column_width=True
)

        if st.button(
            "Analizar hoja",
            type="primary",
            use_container_width=True
        ):

            with st.spinner("Analizando imagen..."):

                model, metadata = get_model()

                result = predict_image(
                    image,
                    model,
                    metadata
                )

            st.divider()
            st.subheader("Resultado de clasificación")

            predicted_class = result["class"]
            confidence = result["confidence"]

            if predicted_class == "Healthy":
                st.success("Hoja clasificada como SANA")
            else:
                st.warning(
                    "Hoja clasificada como AFECTADA"
                )

            st.metric(
                "Puntuación de la clase predicha",
                f"{confidence * 100:.2f}%"
            )

            st.write("Puntuaciones del modelo:")

            st.write("Healthy")
            st.progress(result["scores"]["Healthy"])

            st.write("Disease")
            st.progress(result["scores"]["Disease"])

            st.info(
                "Esta aplicación es un prototipo "
                "académico. Sus resultados no "
                "constituyen un diagnóstico "
                "fitosanitario definitivo."
            )

    except (UnidentifiedImageError, OSError):
        st.error(
            "No fue posible abrir la imagen. "
            "Selecciona un archivo JPG o PNG válido."
        )

    except Exception as error:
        st.error(
            "Ocurrió un error durante la predicción."
        )
        st.exception(error)

st.divider()

st.caption(
    "Proyecto académico | TensorFlow · "
    "MobileNetV2 · Streamlit"
)
