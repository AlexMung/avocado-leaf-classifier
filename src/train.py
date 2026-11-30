
from pathlib import Path
import json
import random

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

# ==========================================
# 1. CONFIGURACIÓN
# ==========================================

SEED = 42
IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 30

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"

MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==========================================
# 2. CARGAR DATASET
# ==========================================

print("\nCargando imágenes...")

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["Disease", "Healthy"],
    seed=SEED,
    shuffle=True
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["Disease", "Healthy"],
    shuffle=False
)

print("Clases:", train_ds.class_names)
print("Clase 0: Disease")
print("Clase 1: Healthy")

AUTOTUNE = tf.data.AUTOTUNE

train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.10),
    tf.keras.layers.RandomZoom(0.10)
], name="augmentation")

# ==========================================
# 4. ARQUITECTURA CNN
# ==========================================

model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(224, 224, 3)),

    augmentation,
    tf.keras.layers.Rescaling(1.0 / 255),

    tf.keras.layers.Conv2D(
        32, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        64, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(
        128, (3, 3), activation="relu", padding="same"
    ),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dropout(0.4),

    tf.keras.layers.Dense(1, activation="sigmoid")
])

# ==========================================
# 5. COMPILACIÓN
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ==========================================
# 6. ENTRENAMIENTO
# ==========================================

callbacks = [
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    ),

    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "best_model.keras"),
        monitor="val_loss",
        save_best_only=True
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    )
]

print("\nIniciando entrenamiento...")

history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=callbacks
)

# ==========================================
# 7. GUARDAR MODELO
# ==========================================

model.save(MODEL_DIR / "cnn_avocado.keras")

metadata = {
    "model_name": "CNN Avocado",
    "image_size": list(IMG_SIZE),
    "class_names": ["Disease", "Healthy"],
    "positive_class": "Healthy",
    "threshold": 0.5,
    "seed": SEED
}

with open(
    MODEL_DIR / "metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

# ==========================================
# 8. GUARDAR HISTORIAL
# ==========================================

history_data = {
    key: [float(value) for value in values]
    for key, values in history.history.items()
}

with open(
    RESULTS_DIR / "training_history.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(history_data, file, indent=4)

# ==========================================
# 9. GRÁFICAS
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(
    history.history["accuracy"],
    label="Entrenamiento"
)
axes[0].plot(
    history.history["val_accuracy"],
    label="Validación"
)
axes[0].set_title("Accuracy")
axes[0].set_xlabel("Época")
axes[0].set_ylabel("Exactitud")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    history.history["loss"],
    label="Entrenamiento"
)
axes[1].plot(
    history.history["val_loss"],
    label="Validación"
)
axes[1].set_title("Loss")
axes[1].set_xlabel("Época")
axes[1].set_ylabel("Pérdida")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_curves.png",
    dpi=200
)

plt.close()

print("\nEntrenamiento finalizado.")
print("Modelo guardado en models/cnn_avocado.keras")
print("Gráficas guardadas en results/training_curves.png")
