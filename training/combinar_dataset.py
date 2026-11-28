from pathlib import Path
from collections import Counter
from PIL import Image
import hashlib
import shutil
import json

# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

ORIGINAL = ROOT / "dataset_split"
EXTERNO = ROOT / "dataset_external_clean"
DESTINO = ROOT / "dataset_dep urado".replace(" ", "")
REGISTRO = ROOT / "results" / "revision_original.json"

CLASES = [
    "calle",
    "desnivel",
    "escalera_baja",
    "escalera_sube",
    "libre",
    "obstaculo"
]

# ==========================================
# 2. CARGAR DECISIONES
# ==========================================

with open(REGISTRO, "r", encoding="utf-8") as f:
    decisiones = json.load(f)

if DESTINO.exists():
    raise SystemExit("El dataset depurado ya existe.")

# ==========================================
# 3. CREAR ESTRUCTURA
# ==========================================

for conjunto in ["train", "validation", "test"]:
    for clase in CLASES:
        (DESTINO / conjunto / clase).mkdir(
            parents=True, exist_ok=True
        )

# ==========================================
# 4. CONSERVAR VALIDACION Y PRUEBA
# ==========================================

hashes = set()

def obtener_hash(archivo):
    with Image.open(archivo) as imagen:
        imagen = imagen.convert("RGB")
        return hashlib.sha256(
            imagen.tobytes()
        ).hexdigest()

for conjunto in ["validation", "test"]:

    for archivo in (ORIGINAL / conjunto).rglob("*.jpg"):

        destino = (
            DESTINO / conjunto /
            archivo.parent.name / archivo.name
        )

        shutil.copy2(archivo, destino)
        hashes.add(obtener_hash(archivo))

# ==========================================
# 5. APLICAR LIMPIEZA ORIGINAL
# ==========================================

estadisticas = Counter()

for archivo in (ORIGINAL / "train").rglob("*.jpg"):

    clave = archivo.relative_to(
        ORIGINAL / "train"
    ).as_posix()

    decision = decisiones.get(clave)

    if decision is None:
        estadisticas["pendientes"] += 1
        continue

    estado = decision["estado"]
    clase = decision["clase"]

    if estado not in ["aprobada", "reclasificada"]:
        estadisticas["rechazadas"] += 1
        continue

    if clase not in CLASES:
        estadisticas["invalidas"] += 1
        continue

    huella = obtener_hash(archivo)

    if huella in hashes:
        estadisticas["duplicadas"] += 1
        continue

    nombre = (
        "original_" +
        archivo.parent.name +
        "_" + archivo.name
    )

    destino = DESTINO / "train" / clase / nombre

    shutil.copy2(archivo, destino)

    hashes.add(huella)
    estadisticas[estado] += 1

# ==========================================
# 6. AGREGAR IMAGENES EXTERNAS
# ==========================================

for clase in CLASES:

    for archivo in (EXTERNO / clase).glob("*.jpg"):

        huella = obtener_hash(archivo)

        if huella in hashes:
            estadisticas["duplicadas"] += 1
            continue

        destino = (
            DESTINO / "train" / clase /
            ("external_" + archivo.name)
        )

        shutil.copy2(archivo, destino)

        hashes.add(huella)
        estadisticas["externas"] += 1

# ==========================================
# 7. MOSTRAR RESULTADOS
# ==========================================

print("\n===== RESUMEN DE LIMPIEZA =====")

for estado, cantidad in estadisticas.items():
    print(f"{estado}: {cantidad}")

print("\n===== DISTRIBUCION FINAL =====")

for conjunto in ["train", "validation", "test"]:

    print(f"\n{conjunto.upper()}")

    total = 0

    for clase in CLASES:

        cantidad = len(list(
            (DESTINO / conjunto / clase).glob("*.jpg")
        ))

        print(f"{clase}: {cantidad}")
        total += cantidad

    print(f"TOTAL: {total}")

print("\nDataset depurado correctamente.")