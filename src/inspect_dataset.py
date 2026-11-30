
from pathlib import Path
from collections import Counter
from PIL import Image, UnidentifiedImageError

# Ruta del dataset
DATASET_DIR = Path("data/raw/Avocado Original_Dataset")

# Extensiones permitidas
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def inspect_dataset():
    if not DATASET_DIR.exists():
        print("ERROR: No se encontró el dataset.")
        return

    print("INSPECCIÓN DEL DATASET")
    print("=" * 45)

    total_images = 0
    invalid_images = 0

    for class_dir in sorted(DATASET_DIR.iterdir()):
        if not class_dir.is_dir():
            continue

        images = [
            file for file in class_dir.rglob("*")
            if file.is_file() and file.suffix.lower() in EXTENSIONS
        ]

        formats = Counter()

        for image_path in images:
            try:
                with Image.open(image_path) as img:
                    img.verify()
                    formats[img.format] += 1
            except (UnidentifiedImageError, OSError, ValueError):
                invalid_images += 1
                print(f"Imagen dañada: {image_path}")

        total_images += len(images)

        print(f"\nClase: {class_dir.name}")
        print(f"Imágenes: {len(images)}")
        print(f"Formatos: {dict(formats)}")

    print("\n" + "=" * 45)
    print(f"Total de imágenes: {total_images}")
    print(f"Imágenes dañadas: {invalid_images}")

if __name__ == "__main__":
    inspect_dataset()
