from pathlib import Path
import shutil
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

ORIGEN = ROOT / "dataset_clean"
DESTINO = ROOT / "dataset_split"

# Separación entre conjuntos para reducir
# la similitud entre fotografías consecutivas.
MARGEN = 15

conteo = Counter()

for carpeta in sorted(ORIGEN.iterdir()):

    if not carpeta.is_dir():
        continue

    clase = carpeta.name

    # Ordenamos las imágenes por su número original.
    imagenes = sorted(
        carpeta.glob("*.jpg"),
        key=lambda x: int(x.stem)
    )

    n = len(imagenes)

    limite_train = int(n * 0.70)
    limite_val = int(n * 0.85)

    conjuntos = {
        "train": imagenes[:limite_train - MARGEN],
        "validation": imagenes[
            limite_train + MARGEN:limite_val - MARGEN
        ],
        "test": imagenes[limite_val + MARGEN:]
    }

    for conjunto, archivos in conjuntos.items():

        destino = DESTINO / conjunto / clase
        destino.mkdir(parents=True, exist_ok=True)

        for imagen in archivos:
            shutil.copy2(imagen, destino / imagen.name)
            conteo[conjunto] += 1

    print(f"\nClase: {clase}")

    for conjunto, archivos in conjuntos.items():
        print(f"  {conjunto}: {len(archivos)}")

print("\nRESUMEN FINAL")

for conjunto, cantidad in conteo.items():
    print(f"{conjunto}: {cantidad}")

print(f"Total utilizado: {sum(conteo.values())}")
print("Dataset preparado correctamente.")