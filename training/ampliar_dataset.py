import json
import hashlib
import tarfile
import random
import csv

import cv2
import numpy as np
import requests

from pathlib import Path
from collections import defaultdict, Counter


# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

FUENTE = ROOT / "dataset_fuentes" / "GuideCaneOD"

DATASET = ROOT / "dataset_experimento_6"

DESTINO = ROOT / "dataset_fuentes" / "seleccion_GuideCaneOD"

DESTINO.mkdir(parents=True, exist_ok=True)

TAR_NOMBRE = "GuideCaneOD_images_val.tar"

TAR_RUTA = FUENTE / TAR_NOMBRE

IMG_SIZE = 224

SEED = 42

random.seed(SEED)

LIMITES = {
    "calle": 266,
    "obstaculo": 391,
    "escaleras_pendientes": 100
}

OBSTACULOS = {
    "barrier",
    "roadblock",
    "pole",
    "trash_bin",
    "hydrant",
    "short_post"
}

for clase in LIMITES:

    (DESTINO / clase).mkdir(
        parents=True,
        exist_ok=True
    )


# ==========================================
# 2. DESCARGAR IMAGENES
# ==========================================

with open(
    FUENTE / "archivos.json",
    encoding="utf-8"
) as f:

    archivos = json.load(f)

archivo = next(
    a for a in archivos
    if a["name"] == TAR_NOMBRE
)

total = archivo["size"]

if not TAR_RUTA.exists() or TAR_RUTA.stat().st_size != total:

    print("\nDescargando imagenes de GuideCaneOD...")

    temporal = TAR_RUTA.with_suffix(".part")

    descargado = 0

    with requests.get(
        archivo["browser_download_url"],
        stream=True,
        timeout=(30, 120)
    ) as r:

        r.raise_for_status()

        with open(temporal, "wb") as f:

            for bloque in r.iter_content(
                chunk_size=1024 * 1024
            ):

                if not bloque:
                    continue

                f.write(bloque)

                descargado += len(bloque)

                print(
                    f"\rDescargado: "
                    f"{descargado / total * 100:.1f}% "
                    f"({descargado / 1048576:.1f} MB)",
                    end=""
                )

    if temporal.stat().st_size != total:

        raise RuntimeError(
            "Descarga incompleta"
        )

    temporal.replace(TAR_RUTA)

print("\nArchivo de imagenes disponible.")


# ==========================================
# 3. CARGAR ANOTACIONES COCO
# ==========================================

with open(
    FUENTE / "anotaciones"
    / "annotations"
    / "instances_val.json",
    encoding="utf-8"
) as f:

    datos = json.load(f)

categorias = {
    c["id"]: c["name"]
    for c in datos["categories"]
}

imagenes = {
    i["id"]: i
    for i in datos["images"]
}

anotaciones = defaultdict(list)

for a in datos["annotations"]:

    anotaciones[a["image_id"]].append(a)


# ==========================================
# 4. ANALIZAR POSICION DE OBJETOS
# ==========================================

def analizar_objeto(anotacion, imagen):

    x, y, w, h = anotacion["bbox"]

    ancho = imagen["width"]
    alto = imagen["height"]

    izquierda = x / ancho
    derecha = (x + w) / ancho

    centro_x = (x + w / 2) / ancho

    base_y = (y + h) / alto

    area = (w * h) / (ancho * alto)

    centro = (
        izquierda < 0.65 and
        derecha > 0.35
    )

    relevancia = (
        centro and
        base_y >= 0.55 and
        area >= 0.012
    )

    puntuacion = (
        area * 3
        + base_y
        - abs(centro_x - 0.5)
    )

    return relevancia, puntuacion, area, base_y


# ==========================================
# 5. SELECCIONAR CANDIDATOS
# ==========================================

candidatos = []

for image_id, imagen in imagenes.items():

    opciones = []

    for a in anotaciones[image_id]:

        if a.get("iscrowd", 0):
            continue

        categoria = categorias[a["category_id"]]

        relevante, score, area, base = analizar_objeto(
            a, imagen
        )

        if (
            categoria == "stairs"
            and area >= 0.035
        ):

            opciones.append((
                "escaleras_pendientes",
                score,
                categoria
            ))

        elif (
            categoria == "crosswalk"
            and relevante
            and area >= 0.04
        ):

            opciones.append((
                "calle",
                score,
                categoria
            ))

        elif (
            categoria in OBSTACULOS
            and relevante
        ):

            opciones.append((
                "obstaculo",
                score,
                categoria
            ))

    if not opciones:
        continue

    clases_posibles = {
        opcion[0]
        for opcion in opciones
    }

    # Evitar escenas ambiguas con varias clases.

    if len(clases_posibles) != 1:
        continue

    clase, score, categoria = max(
        opciones,
        key=lambda o: o[1]
    )

    candidatos.append({
        "image_id": image_id,
        "archivo": Path(imagen["file_name"]).name,
        "clase": clase,
        "categoria_original": categoria,
        "score": score
    })

print("\nCandidatos encontrados:")

for clase, cantidad in Counter(
    c["clase"] for c in candidatos
).items():

    print(clase, cantidad)


# ==========================================
# 6. PERCEPTUAL HASH
# ==========================================

def phash(imagen):

    gris = cv2.cvtColor(
        imagen,
        cv2.COLOR_BGR2GRAY
    )

    pequena = cv2.resize(
        gris,
        (32, 32),
        interpolation=cv2.INTER_AREA
    )

    dct = cv2.dct(
        pequena.astype(np.float32)
    )

    frecuencias = dct[:8, :8].flatten()[1:]

    mediana = np.median(frecuencias)

    resultado = 0

    for bit in frecuencias > mediana:

        resultado = (
            resultado << 1
        ) | int(bit)

    return resultado


def distancia_hash(a, b):

    return (a ^ b).bit_count()


# ==========================================
# 7. CARGAR HASHES DEL DATASET ACTUAL
# ==========================================

hashes = []

print("\nAnalizando imagenes existentes...")

for conjunto in ["train", "validation"]:

    carpeta = DATASET / conjunto

    for ruta in carpeta.rglob("*"):

        if ruta.suffix.lower() not in [
            ".jpg", ".jpeg", ".png"
        ]:
            continue

        imagen = cv2.imread(str(ruta))

        if imagen is not None:

            hashes.append(
                phash(imagen)
            )

print(f"Hashes registrados: {len(hashes)}")


def es_duplicado(imagen):

    nuevo = phash(imagen)

    for anterior in hashes:

        if distancia_hash(nuevo, anterior) <= 5:

            return True, nuevo

    return False, nuevo


# ==========================================
# 8. EXTRAER SOLO IMAGENES CANDIDATAS
# ==========================================

seleccion = Counter()

rechazadas = Counter()

registro = []

candidatos.sort(
    key=lambda c: c["archivo"]
)

random.shuffle(candidatos)

print("\nSeleccionando fotografias diversas...\n")

with tarfile.open(TAR_RUTA, "r:") as tar:

    miembros = {
        Path(m.name).name: m
        for m in tar.getmembers()
        if m.isfile()
    }

    for candidato in candidatos:

        clase = candidato["clase"]

        if seleccion[clase] >= LIMITES[clase]:
            continue

        nombre = candidato["archivo"]

        miembro = miembros.get(nombre)

        if miembro is None:

            rechazadas["archivo_no_encontrado"] += 1

            continue

        contenido = tar.extractfile(miembro).read()

        imagen = cv2.imdecode(
            np.frombuffer(contenido, np.uint8),
            cv2.IMREAD_COLOR
        )

        if imagen is None:

            rechazadas["imagen_invalida"] += 1

            continue

        imagen = cv2.resize(
            imagen,
            (IMG_SIZE, IMG_SIZE),
            interpolation=cv2.INTER_AREA
        )

        duplicado, nuevo_hash = es_duplicado(
            imagen
        )

        if duplicado:

            rechazadas["duplicado"] += 1

            continue

        identificador = hashlib.sha256(
            contenido
        ).hexdigest()[:16]

        nombre_final = (
            f"guidecane_{identificador}.jpg"
        )

        salida = DESTINO / clase / nombre_final

        guardada = cv2.imwrite(
            str(salida),
            imagen,
            [cv2.IMWRITE_JPEG_QUALITY, 95]
        )

        if not guardada:

            rechazadas["error_guardado"] += 1

            continue

        hashes.append(nuevo_hash)

        seleccion[clase] += 1

        registro.append({

            "archivo": nombre_final,

            "clase_propuesta": clase,

            "categoria_original":
                candidato["categoria_original"],

            "fuente": "GuideCaneOD",

            "conjunto_original": "val",

            "archivo_original": nombre,

            "puntuacion": candidato["score"]

        })

        print(
            f"\rCalle: {seleccion['calle']} | "
            f"Obstaculo: {seleccion['obstaculo']} | "
            f"Escaleras: "
            f"{seleccion['escaleras_pendientes']}",
            end=""
        )


# ==========================================
# 9. GUARDAR REGISTRO
# ==========================================

campos = [
    "archivo",
    "clase_propuesta",
    "categoria_original",
    "fuente",
    "conjunto_original",
    "archivo_original",
    "puntuacion"
]

with open(
    DESTINO / "registro.csv",
    "w",
    newline="",
    encoding="utf-8"
) as f:

    escritor = csv.DictWriter(
        f,
        fieldnames=campos
    )

    escritor.writeheader()

    escritor.writerows(registro)


# ==========================================
# 10. RESUMEN FINAL
# ==========================================

print("\n\n" + "=" * 55)

print("SELECCION AUTOMATICA FINALIZADA")

print("=" * 55)

for clase, limite in LIMITES.items():

    print(
        f"{clase:25s}: "
        f"{seleccion[clase]} / {limite}"
    )

print("\nImagenes rechazadas:")

for motivo, cantidad in rechazadas.items():

    print(motivo, cantidad)

print(
    "\nTotal seleccionado:",
    sum(seleccion.values())
)

print("\nImagenes guardadas en:")

print(DESTINO)

print("\nNo se modifico el dataset anterior.")

print("Las etiquetas seleccionadas son provisionales.")