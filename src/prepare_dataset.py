
from pathlib import Path
from collections import Counter
from sklearn.model_selection import train_test_split
import shutil

# Configuración
SOURCE = Path("data/raw/Avocado Original_Dataset")
DESTINATION = Path("data/processed")

CLASSES = ["Disease", "Healthy"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RANDOM_STATE = 42

def prepare_dataset():
    if not SOURCE.is_dir():
        raise FileNotFoundError(f"No existe: {SOURCE}")

    # Evitar sobrescribir una división existente
    if any((DESTINATION / split).exists()
           for split in ["train", "val", "test"]):
        raise FileExistsError(
            "Ya existen conjuntos procesados. "
            "Revísalos antes de generar otra división."
        )

    paths = []
    labels = []

    # Reunir imágenes y etiquetas
    for class_name in CLASSES:
        class_dir = SOURCE / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"No existe la clase: {class_dir}"
            )

        images = sorted(
            path for path in class_dir.rglob("*")
            if path.is_file()
            and path.suffix.lower() in EXTENSIONS
        )

        for path in images:
            paths.append(path)
            labels.append(class_name)

    # 70% entrenamiento, 30% temporal
    train_paths, temp_paths, train_y, temp_y = (
        train_test_split(
            paths,
            labels,
            test_size=0.30,
            stratify=labels,
            random_state=RANDOM_STATE
        )
    )

    # Dividir el 30% restante en dos mitades
    val_paths, test_paths, val_y, test_y = (
        train_test_split(
            temp_paths,
            temp_y,
            test_size=0.50,
            stratify=temp_y,
            random_state=RANDOM_STATE
        )
    )

    splits = {
        "train": (train_paths, train_y),
        "val": (val_paths, val_y),
        "test": (test_paths, test_y)
    }

    # Copiar imágenes a sus conjuntos
    for split_name, (image_paths, y) in splits.items():
        for source_path, label in zip(image_paths, y):
            relative_path = source_path.relative_to(
                SOURCE / label
            )

            target = (
                DESTINATION / split_name
                / label / relative_path
            )

            target.parent.mkdir(
                parents=True, exist_ok=True
            )

            shutil.copy2(source_path, target)

    # Mostrar distribución final
    print("\nDIVISIÓN DEL DATASET")
    print("=" * 45)

    for split_name, (_, y) in splits.items():
        counts = Counter(y)

        print(f"\n{split_name.upper()}")
        for class_name in CLASSES:
            print(f"  {class_name}: {counts[class_name]}")
        print(f"  Total: {len(y)}")

    print("\nDataset preparado correctamente.")

if __name__ == "__main__":
    prepare_dataset()
