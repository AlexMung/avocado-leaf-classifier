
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
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed" / "test"
MODEL_PATH = ROOT / "models" / "best_model.keras"
METADATA_PATH = ROOT / "models" / "metadata.json"

RESULTS_DIR = ROOT / "results" / "cnn"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 16

# ==========================================
# 2. CARGAR CONFIGURACIÓN
# ==========================================

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    metadata = json.load(file)

CLASS_NAMES = metadata["class_names"]
IMG_SIZE = tuple(metadata["image_size"])
THRESHOLD = metadata.get("threshold", 0.5)

print("Clases:", CLASS_NAMES)
print("Tamaño de imagen:", IMG_SIZE)

# ==========================================
# 3. CARGAR DATOS DE PRUEBA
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
# 4. CARGAR MODELO
# ==========================================

print("\nCargando modelo CNN...")

model = tf.keras.models.load_model(MODEL_PATH)

# El modelo incluye Rescaling(1/255).
# No debemos normalizar nuevamente las imágenes.

# ==========================================
# 5. GENERAR PREDICCIONES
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
# 6. CALCULAR MÉTRICAS
# ==========================================

accuracy = accuracy_score(y_true, y_pred)

precision = precision_score(
    y_true, y_pred, zero_division=0
)

recall = recall_score(
    y_true, y_pred, zero_division=0
)

f1 = f1_score(
    y_true, y_pred, zero_division=0
)

print("\nRESULTADOS CNN BÁSICA")
print("=" * 45)

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1-score:  {f1:.4f}")

print("\nREPORTE DE CLASIFICACIÓN")

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1],
    target_names=CLASS_NAMES,
    zero_division=0
)

print(report)

# ==========================================
# 7. MATRIZ DE CONFUSIÓN
# ==========================================

cm = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=CLASS_NAMES
)

display.plot(
    cmap="Blues",
    values_format="d"
)

plt.title("Matriz de confusión - CNN básica")
plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "confusion_matrix.png",
    dpi=200
)

plt.close()

# ==========================================
# 8. GUARDAR RESULTADOS
# ==========================================

metrics = {
    "model": "CNN básica",
    "model_file": "best_model.keras",
    "test_samples": int(len(y_true)),
    "positive_class": CLASS_NAMES[1],
    "threshold": THRESHOLD,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "confusion_matrix": cm.tolist()
}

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

print("\nEvaluación completada.")
print("Resultados guardados en results/cnn/")
