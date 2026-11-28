"""Descarga unas pocas fotos de escaleras (Wikimedia Commons) para reforzar escalera_baja/escalera_sube. Procedencia en procedencia.csv."""
from pathlib import Path
import requests, csv, re
from io import BytesIO
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parent.parent; D = ROOT / "dataset_external_escaleras"
API = "https://commons.wikimedia.org/w/api.php"
H = {"User-Agent": "CaminoSeguroIA/2.0 (proyecto academico)"}
BUSQ = {"escalera_baja": ["stairs going down", "staircase viewed from above", "steps descending indoor"],
        "escalera_sube": ["stairs going up", "staircase viewed from below", "indoor staircase steps ascending"]}
N = 12; filas = []
for cl, qs in BUSQ.items():
    (D / cl).mkdir(parents=True, exist_ok=True); n = 0; vistos = set()
    for q in qs:
        r = requests.get(API, headers=H, params=dict(action="query", format="json", generator="search", gsrsearch=f"{q} filetype:bitmap", gsrnamespace=6, gsrlimit=25,
                         prop="imageinfo", iiprop="url|extmetadata|size", iiurlwidth=640), timeout=30).json()
        for p in (r.get("query", {}).get("pages", {}) or {}).values():
            ii = p["imageinfo"][0]; md = ii.get("extmetadata", {}); lic = md.get("LicenseShortName", {}).get("value", "")
            if p["title"] in vistos or not re.match(r"CC|Public", lic) or ii["width"] < 600 or n >= N: continue
            vistos.add(p["title"])
            try:
                im = ImageOps.exif_transpose(Image.open(BytesIO(requests.get(ii["thumburl"], headers=H, timeout=30).content)).convert("RGB"))
            except Exception: continue
            fn = f"{cl}_{n:02d}.jpg"; im.save(D / cl / fn, quality=92); n += 1
            filas.append((cl, fn, p["title"], ii["descriptionurl"], lic, re.sub("<[^>]+>", "", md.get("Artist", {}).get("value", ""))))
with open(D / "procedencia.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["clase", "archivo", "titulo", "url", "licencia", "autor"]); w.writerows(filas)
print(len(filas))
