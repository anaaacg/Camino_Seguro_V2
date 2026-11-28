
from pathlib import Path
import cv2
import shutil
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

ORIGEN = ROOT / "dataset_external"
APROBADAS = ROOT / "dataset_external_clean"
RECHAZADAS = ROOT / "dataset_rejected"

APROBADAS.mkdir(exist_ok=True)
RECHAZADAS.mkdir(exist_ok=True)

CLASES = [
    "calle",
    "desnivel",
    "escalera_baja",
    "escalera_sube",
    "libre",
    "obstaculo"
]

archivos = []

for clase in CLASES:

    (APROBADAS / clase).mkdir(exist_ok=True)
    (RECHAZADAS / clase).mkdir(exist_ok=True)

    for archivo in sorted(
        (ORIGEN / clase).glob("*.jpg")
    ):

        # Evitar revisar nuevamente una imagen.
        if (APROBADAS / clase / archivo.name).exists():
            continue

        if (RECHAZADAS / clase / archivo.name).exists():
            continue

        archivos.append((clase, archivo))

total = len(archivos)

print(f"Imagenes pendientes: {total}")
print("A = Aprobar")
print("R = Rechazar")
print("S = Saltar")
print("Q = Salir")

aprobadas = 0
rechazadas = 0

cv2.namedWindow(
    "CaminoSeguro - Revision",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "CaminoSeguro - Revision",
    850, 750
)

for i, (clase, archivo) in enumerate(archivos):

    imagen = cv2.imread(str(archivo))

    if imagen is None:
        continue

    h, w = imagen.shape[:2]

    escala = min(800 / w, 600 / h)

    imagen = cv2.resize(
        imagen,
        (int(w * escala), int(h * escala))
    )

    canvas = np.zeros(
        (740, 850, 3),
        dtype=np.uint8
    )

    h, w = imagen.shape[:2]

    x = (850 - w) // 2
    y = 65 + (600 - h) // 2

    canvas[y:y+h, x:x+w] = imagen

    cv2.putText(
        canvas,
        f"{clase} | {i+1}/{total}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (255, 255, 255),
        2
    )

    cv2.putText(
        canvas,
        "A: Aprobar | R: Rechazar | S: Saltar | Q: Salir",
        (20, 710),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1
    )

    cv2.imshow(
        "CaminoSeguro - Revision",
        canvas
    )

    while True:

        tecla = cv2.waitKey(0) & 0xFF

        if tecla in [ord("a"), ord("A")]:

            shutil.copy2(
                archivo,
                APROBADAS / clase / archivo.name
            )

            aprobadas += 1
            break

        elif tecla in [ord("r"), ord("R")]:

            shutil.copy2(
                archivo,
                RECHAZADAS / clase / archivo.name
            )

            rechazadas += 1
            break

        elif tecla in [ord("s"), ord("S")]:
            break

        elif tecla in [ord("q"), ord("Q"), 27]:

            cv2.destroyAllWindows()

            print("Revision pausada.")
            print(f"Aprobadas: {aprobadas}")
            print(f"Rechazadas: {rechazadas}")

            raise SystemExit

cv2.destroyAllWindows()

print("\nREVISION FINALIZADA")
print(f"Aprobadas: {aprobadas}")
print(f"Rechazadas: {rechazadas}")

print("\nTOTAL ACUMULADO:")

for clase in CLASES:

    cantidad = len(list(
        (APROBADAS / clase).glob("*.jpg")
    ))

    print(f"{clase}: {cantidad}")
