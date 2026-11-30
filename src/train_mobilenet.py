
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
BATCH_SIZE = 8

INITIAL_EPOCHS = 15
FINE_TUNING_EPOCHS = 10

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results" / "mobilenet"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ==========================================
# 2. CARGAR IMÁGENES
# ==========================================

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "train",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["Disease", "Healthy"],
    shuffle=True,
    seed=SEED
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_DIR / "val",
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="binary",
    class_names=["Disease", "Healthy"],
    shuffle=False
)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.prefetch(tf.data.AUTOTUNE)

# ==========================================
# 3. DATA AUGMENTATION
# ==========================================

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.10),
    tf.keras.layers.RandomZoom(0.10)
])

# ==========================================
# 4. CARGAR MOBILENETV2
# ==========================================

base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False

inputs = tf.keras.Input(shape=(224, 224, 3))

x = augmentation(inputs)

x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

x = base_model(x, training=False)

x = tf.keras.layers.GlobalAveragePooling2D()(x)

x = tf.keras.layers.Dense(
    64, activation="relu"
)(x)

x = tf.keras.layers.Dropout(0.4)(x)

outputs = tf.keras.layers.Dense(
    1, activation="sigmoid"
)(x)

model = tf.keras.Model(inputs, outputs)

# ==========================================
# 5. ENTRENAR CABEZA CLASIFICADORA
# ==========================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("\nFASE 1: TRANSFER LEARNING")

history_initial = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=INITIAL_EPOCHS,
    callbacks=[
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        )
    ]
)

# ==========================================
# 6. FINE-TUNING
# ==========================================

print("\nFASE 2: FINE-TUNING")

base_model.trainable = True

# Congelar todas excepto las últimas 20 capas
for layer in base_model.layers[:-20]:
    layer.trainable = False

# Mantener BatchNormalization congeladas
for layer in base_model.layers:
    if isinstance(
        layer, tf.keras.layers.BatchNormalization
    ):
        layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

checkpoint_path = MODEL_DIR / "mobilenet_best.keras"

history_fine = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=FINE_TUNING_EPOCHS,
    callbacks=[
    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=str(MODEL_DIR / "mobilenet_head_best.keras"),
        monitor="val_loss",
        save_best_only=True
    )
]
)

# ==========================================
# 7. GUARDAR MODELO
# ==========================================

model.save(MODEL_DIR / "mobilenet_final.keras")

metadata = {
    "model_name": "MobileNetV2",
    "image_size": list(IMG_SIZE),
    "class_names": ["Disease", "Healthy"],
    "positive_class": "Healthy",
    "threshold": 0.5,
    "preprocessing": "mobilenet_v2_preprocess_input",
    "preprocessing_in_model": True
}

with open(
    MODEL_DIR / "mobilenet_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

# ==========================================
# 8. GUARDAR HISTORIAL
# ==========================================

history = {}

for key in history_initial.history:
    history[key] = (
        history_initial.history[key]
        + history_fine.history[key]
    )

with open(
    RESULTS_DIR / "training_history.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        {
            key: [float(v) for v in values]
            for key, values in history.items()
        },
        file,
        indent=4
    )

# ==========================================
# 9. GRÁFICAS
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

for ax, metric, title in zip(
    axes,
    ["accuracy", "loss"],
    ["Accuracy", "Loss"]
):
    ax.plot(
        history[metric],
        label="Entrenamiento"
    )

    ax.plot(
        history["val_" + metric],
        label="Validación"
    )

    ax.axvline(
        len(history_initial.history[metric]) - 0.5,
        linestyle="--",
        color="gray",
        label="Inicio fine-tuning"
    )

    ax.set_title(title)
    ax.set_xlabel("Época")
    ax.legend()
    ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "training_curves.png",
    dpi=200
)

plt.close()

print("\nEntrenamiento MobileNetV2 finalizado.")
print("Modelo guardado en models/")
