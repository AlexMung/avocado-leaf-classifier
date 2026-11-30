
from pathlib import Path
import json

import numpy as np
import tensorflow as tf
from PIL import Image

# Rutas del proyecto
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "mobilenet_final.keras"
METADATA_PATH = ROOT / "models" / "mobilenet_metadata.json"


def load_classifier():
    """Carga el modelo y sus metadatos."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"No se encontró el modelo: {MODEL_PATH}"
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"No se encontraron los metadatos: {METADATA_PATH}"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH,
        compile=False
    )

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    return model, metadata


def predict_image(image, model, metadata):
    """Clasifica una imagen de hoja de aguacate."""

    image_size = tuple(metadata["image_size"])
    class_names = metadata["class_names"]
    threshold = float(metadata.get("threshold", 0.5))

    # Convertir imagen a RGB
    image = image.convert("RGB")

    # Redimensionar
    image = image.resize(
        (image_size[1], image_size[0]),
        Image.Resampling.BILINEAR
    )

    # Convertir a arreglo NumPy
    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    # Añadir dimensión de batch
    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    # IMPORTANTE:
    # MobileNetV2 ya incluye preprocess_input
    # dentro del modelo entrenado.
    # No normalizar nuevamente aquí.

    probability_healthy = float(
        model.predict(
            image_array,
            verbose=0
        )[0][0]
    )

    predicted_index = (
        1 if probability_healthy >= threshold else 0
    )

    predicted_class = class_names[predicted_index]

    scores = {
        class_names[0]: 1.0 - probability_healthy,
        class_names[1]: probability_healthy
    }

    return {
        "class": predicted_class,
        "confidence": scores[predicted_class],
        "scores": scores
    }
