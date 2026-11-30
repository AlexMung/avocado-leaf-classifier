
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Carpeta principal del proyecto
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# Leer métricas reales de ambos modelos
with open(RESULTS / "cnn" / "metrics.json", encoding="utf-8") as f:
    cnn = json.load(f)

with open(RESULTS / "mobilenetv2" / "metrics.json", encoding="utf-8") as f:
    mobilenet = json.load(f)

# Verificar que los resultados sean comparables
assert cnn["test_samples"] == mobilenet["test_samples"]
assert cnn["positive_class"] == mobilenet["positive_class"]

metrics = ["accuracy", "precision", "recall", "f1_score"]
labels = ["Accuracy", "Precision", "Recall", "F1-score"]

cnn_values = [cnn[m] * 100 for m in metrics]
mobilenet_values = [mobilenet[m] * 100 for m in metrics]

x = np.arange(len(labels))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))

bars1 = ax.bar(
    x - width / 2, cnn_values, width,
    label="CNN básica", color="#E69F00"
)

bars2 = ax.bar(
    x + width / 2, mobilenet_values, width,
    label="MobileNetV2", color="#0072B2"
)

ax.set_title("Comparación de modelos - Hojas de aguacate")
ax.set_ylabel("Porcentaje (%)")
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylim(0, 100)
ax.legend()
ax.grid(axis="y", alpha=0.2)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.2f}%",
            (bar.get_x() + bar.get_width() / 2, height),
            ha="center",
            va="bottom",
            xytext=(0, 3),
            textcoords="offset points",
            fontsize=9
        )

fig.tight_layout()

# Guardar resultado
output_dir = RESULTS / "comparison"
output_dir.mkdir(parents=True, exist_ok=True)

output_file = output_dir / "model_comparison.png"
fig.savefig(output_file, dpi=300, bbox_inches="tight")

print(f"Gráfica guardada en: {output_file}")

plt.show()
