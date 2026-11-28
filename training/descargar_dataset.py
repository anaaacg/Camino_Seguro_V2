
from pathlib import Path
import requests
import time
import csv
import hashlib
from io import BytesIO
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DESTINO = ROOT / "dataset_external"
DESTINO.mkdir(exist_ok=True)

API = "https://commons.wikimedia.org/w/api.php"

session = requests.Session()
session.headers.update({
    "User-Agent": "CaminoSeguroIA/2.0 (contacto: ana.cabrera@ucb.edu.bo)"
})

from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

reintentos = Retry(
    total=4,
    backoff_factor=10,
    status_forcelist=[429, 503],
    respect_retry_after_header=True,
    allowed_methods=["GET"]
)

session.mount(
    "https://",
    HTTPAdapter(max_retries=reintentos)
)
# Busquedas para cada clase

BUSQUEDAS = {
    "calle": [
        "residential street",
        "urban asphalt road",
        "pedestrian crossing",
        "concrete street"
    ],
    "desnivel": [
        "sidewalk curb",
        "uneven pavement",
        "single concrete step",
        "broken sidewalk"
    ],
    "escalera_baja": [
        "stairs viewed from above",
        "descending staircase",
        "downward stairs",
        "staircase looking down"
    ],
    "escalera_sube": [
        "stairs viewed from below",
        "ascending staircase",
        "outdoor staircase",
        "concrete stairs"
    ],
    "libre": [
        "empty corridor",
        "pedestrian walkway",
        "empty sidewalk",
        "indoor hallway"
    ],
    "obstaculo": [
        "bollard sidewalk",
        "bicycle on sidewalk",
        "trash bin sidewalk",
        "obstructed walkway"
    ]
}

LIMITE_POR_BUSQUEDA = 30

registro = DESTINO / "procedencia.csv"

descargadas = set()

for archivo in DESTINO.rglob("*.jpg"):
    descargadas.add(archivo.stem)

nuevo_registro = not registro.exists()

with open(
    registro, "a",
    newline="", encoding="utf-8"
) as csvfile:

    writer = csv.writer(csvfile)

    if nuevo_registro:
        writer.writerow([
            "clase_propuesta",
            "archivo",
            "busqueda",
            "titulo",
            "autor",
            "licencia",
            "licencia_url",
            "fuente"
        ])

    for clase, consultas in BUSQUEDAS.items():

        carpeta = DESTINO / clase
        carpeta.mkdir(exist_ok=True)

        print(f"\n===== {clase.upper()} =====")

        for consulta in consultas:

            print(f"\nBuscando: {consulta}")

            params = {
                "action": "query",
                "generator": "search",
                "gsrsearch": consulta,
                "gsrnamespace": 6,
                "gsrlimit": LIMITE_POR_BUSQUEDA,
                "prop": "imageinfo",
                "iiprop": "url|mime|extmetadata",
                "iiurlwidth": 512,
                "format": "json"
            }

            try:
                respuesta = session.get(
                    API, params=params, timeout=30
                )

                respuesta.raise_for_status()

                datos = respuesta.json()

                paginas = datos.get(
                    "query", {}
                ).get("pages", {})

                for pagina in paginas.values():

                    try:
                        info = pagina["imageinfo"][0]

                        if info.get("mime") not in [
                            "image/jpeg",
                            "image/png"
                        ]:
                            continue

                        metadata = info.get(
                            "extmetadata", {}
                        )

                        def meta(nombre):
                            return metadata.get(
                                nombre, {}
                            ).get("value", "")

                        licencia = meta("LicenseShortName")

                        if not licencia.startswith((
                            "CC BY", "CC0", "Public domain"
                        )):
                            continue

                        url = info.get(
                            "thumburl", info["url"]
                        )

                        identificador = hashlib.sha256(
                            info["url"].encode()
                        ).hexdigest()[:20]

                        if identificador in descargadas:
                            continue

                        r = session.get(url, timeout=30)

                        if r.status_code == 429:
                            print("Limite de solicitudes.")
                            raise SystemExit(
                                "Ejecuta nuevamente mas tarde."
                            )

                        r.raise_for_status()

                        imagen = Image.open(
                            BytesIO(r.content)
                        )

                        imagen = ImageOps.exif_transpose(
                            imagen
                        ).convert("RGB")

                        if min(imagen.size) < 128:
                            continue

                        imagen.thumbnail((512, 512))

                        nombre = identificador + ".jpg"

                        imagen.save(
                            carpeta / nombre,
                            quality=92
                        )

                        descargadas.add(identificador)

                        writer.writerow([
                            clase,
                            nombre,
                            consulta,
                            pagina["title"],
                            meta("Artist"),
                            licencia,
                            meta("LicenseUrl"),
                            info.get("descriptionurl", url)
                        ])

                        csvfile.flush()

                        print(f"Descargada: {nombre}")

                        time.sleep(1)

                    except Exception as e:
                        print(f"Imagen omitida: {e}")

            except Exception as e:
                print(f"Error de busqueda: {e}")

            time.sleep(2)

print("\n===== RESUMEN FINAL =====")

for clase in BUSQUEDAS:
    cantidad = len(
        list((DESTINO / clase).glob("*.jpg"))
    )

    print(f"{clase}: {cantidad}")

print("\nDescarga finalizada.")
