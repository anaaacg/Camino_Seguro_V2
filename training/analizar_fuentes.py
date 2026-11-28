import json

from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent

FUENTE = (
    ROOT
    / "dataset_fuentes"
    / "GuideCaneOD"
    / "anotaciones"
    / "annotations"
)

for conjunto in ["train", "val", "test"]:

    ruta = FUENTE / f"instances_{conjunto}.json"

    if not ruta.exists():

        print(f"No encontrado: {ruta}")
        continue

    with open(ruta, encoding="utf-8") as f:

        datos = json.load(f)

    categorias = {
        c["id"]: c["name"]
        for c in datos["categories"]
    }

    conteo_objetos = Counter()

    imagenes_por_clase = {
        nombre: set()
        for nombre in categorias.values()
    }

    for anotacion in datos["annotations"]:

        clase = categorias[
            anotacion["category_id"]
        ]

        conteo_objetos[clase] += 1

        imagenes_por_clase[clase].add(
            anotacion["image_id"]
        )

    print("\n" + "=" * 65)

    print(f"GUIDECANEOD - {conjunto.upper()}")

    print("=" * 65)

    print(
        f"Imagenes totales: {len(datos['images'])}"
    )

    print(
        f"Anotaciones totales: {len(datos['annotations'])}"
    )

    print()

    print(
        f"{'CATEGORIA':25s}"
        f"{'OBJETOS':>12s}"
        f"{'IMAGENES':>12s}"
    )

    print("-" * 50)

    for clase in sorted(imagenes_por_clase):

        cantidad = len(
            imagenes_por_clase[clase]
        )

        print(
            f"{clase:25s}"
            f"{conteo_objetos[clase]:12d}"
            f"{cantidad:12d}"
        )

    print("\nEjemplo de metadatos de una imagen:")

    print(
        json.dumps(
            datos["images"][0],
            indent=4
        )
    )

print("\nANALISIS FINALIZADO")