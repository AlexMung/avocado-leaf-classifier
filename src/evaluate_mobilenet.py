
from pathlib import Path
import json

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# CONFIGURACIÓN
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed" / "test"
MODEL_PATH = ROOT / "models" / "mobilenet_final.keras"
METADATA_PATH = ROOT / "models" / "mobilenet_metadata.json"

RESULTS_DIR = ROOT / "results" / "mobilenet"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 8

# ==========================================
# CARGAR METADATOS
# ==========================================

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

CLASS_NAMES = metadata["class_names"]
IMG_SIZE = tuple(metadata["image_size"])
THRESHOLD = metadata.get("threshold", 0.5)

# ==========================================
# CARGAR IMÁGENES DE PRUEBA
# ==========================================

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=CLASS_NAMES,
    shuffle=False
)

# ==========================================
# CARGAR MOBILENETV2
# ==========================================

print("\nCargando MobileNetV2...")

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

# El preprocesamiento ya está dentro del modelo.
# No normalizar nuevamente las imágenes.

# ==========================================
# PREDICCIONES
# ==========================================

y_true = np.concatenate([
    labels.numpy().ravel()
    for _, labels in test_ds
]).astype(int)

probabilities = model.predict(
    test_ds,
    verbose=1
).ravel()

y_pred = (
    probabilities >= THRESHOLD
).astype(int)

# ==========================================
# MÉTRICAS
# ==========================================

metrics = {
    "model": "MobileNetV2",
    "model_file": MODEL_PATH.name,
    "test_samples": int(len(y_true)),
    "positive_class": CLASS_NAMES[1],
    "threshold": float(THRESHOLD),
    "accuracy": float(
        accuracy_score(y_true, y_pred)
    ),
    "precision": float(
        precision_score(y_true, y_pred, zero_division=0)
    ),
    "recall": float(
        recall_score(y_true, y_pred, zero_division=0)
    ),
    "f1_score": float(
        f1_score(y_true, y_pred, zero_division=0)
    )
}

print("\nRESULTADOS MOBILENETV2")
print("=" * 45)

for key in ["accuracy", "precision", "recall", "f1_score"]:
    print(f"{key}: {metrics[key]:.4f}")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=CLASS_NAMES,
    zero_division=0
)

print("\nREPORTE DE CLASIFICACIÓN")
print(report)

# ==========================================
# MATRIZ DE CONFUSIÓN
# ==========================================

cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

metrics["confusion_matrix"] = cm.tolist()

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Matriz de confusión - MobileNetV2")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=200
)

plt.close()

# ==========================================
# GUARDAR RESULTADOS
# ==========================================

with open(
    RESULTS_DIR / "metrics.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metrics, file, indent=4)

with open(
    RESULTS_DIR / "classification_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("\nEvaluación finalizada correctamente.")
print("Resultados guardados en results/mobilenet/")
