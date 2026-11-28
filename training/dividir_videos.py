"""Divide los recorridos de videos_universidad por BLOQUES cronologicos (nunca por fotograma): solo las escaleras (baja/sube),
donde el modelo falla, aportan la primera parte al entrenamiento; un recorrido de separacion; el resto queda como TEST.
Las demas clases quedan 100% test. Salida: results/auditoria/videos_split.csv y extra_videos.csv (para EXTRA=)."""
import csv
from pathlib import Path
from cs_lib import ROOT, CLASSES, A
FR = ROOT / "videos_frames"; FRAC = 0.55
split = {}
for c, cl in enumerate(CLASSES):
    ids = sorted({f.name.rsplit("_", 1)[0] for f in (FR / cl).glob("*.jpg")})
    n_tr = round(len(ids) * FRAC) if cl.startswith("escalera") else 0
    for i, v in enumerate(ids): split[v] = "train" if i < n_tr else ("gap" if (i == n_tr and n_tr) else "test")
with open(A / "videos_split.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["video_id", "split"]); w.writerows(split.items())
with open(A / "extra_videos.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["path", "label", "fuente"]); n = 0
    for c, cl in enumerate(CLASSES):
        for p in sorted((FR / cl).glob("*.jpg")):
            if split[p.name.rsplit("_", 1)[0]] == "train": w.writerow([f"videos_frames/{cl}/{p.name}", c, "video_campus"]); n += 1
from collections import Counter
print(Counter(split.values()), "frames train:", n)
