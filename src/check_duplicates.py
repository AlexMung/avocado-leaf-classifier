
from pathlib import Path
from collections import defaultdict
import hashlib

DATASET_DIR = Path("data/raw/Avocado Original_Dataset")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def calculate_hash(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            sha256.update(chunk)

    return sha256.hexdigest()

def check_duplicates():
    if not DATASET_DIR.is_dir():
        print("ERROR: No se encontró el dataset.")
        return

    hashes = defaultdict(list)

    images = sorted(
        path for path in DATASET_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSIONS
    )

    for image in images:
        image_hash = calculate_hash(image)
        hashes[image_hash].append(image)

    duplicates = [
        paths for paths in hashes.values()
        if len(paths) > 1
    ]

    print("VERIFICACIÓN DE DUPLICADOS")
    print("=" * 45)
    print(f"Imágenes analizadas: {len(images)}")
    print(f"Grupos de duplicados exactos: {len(duplicates)}")
    print(f"Copias adicionales: {sum(len(g)-1 for g in duplicates)}")

    for index, group in enumerate(duplicates, start=1):
        print(f"\nGrupo {index}:")
        for path in group:
            print(f"  {path}")

if __name__ == "__main__":
    check_duplicates()
