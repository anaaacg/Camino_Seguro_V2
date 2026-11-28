"""Extrae fotogramas de videos_universidad/<clase>/* a videos_frames/<clase>/<video_id>_<t>.jpg
(1 fotograma cada PASO_S segundos). Cada video = un recorrido (se mantiene en el nombre)."""
from pathlib import Path
import cv2, csv
ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "videos_universidad"; DST = ROOT / "videos_frames"; PASO_S = 0.5
filas = []
for cdir in sorted(SRC.iterdir()):
    if not cdir.is_dir(): continue
    for i, f in enumerate(sorted(cdir.iterdir())):
        vid = f"{cdir.name}_{i:02d}"
        out = DST / cdir.name; out.mkdir(parents=True, exist_ok=True)
        if f.suffix.lower() in (".jpg", ".jpeg", ".png"):
            im = cv2.imread(str(f)); cv2.imwrite(str(out / f"{vid}_img.jpg"), im)
            filas.append((cdir.name, vid, f.name, 0, 1, im.shape[1], im.shape[0])); continue
        cap = cv2.VideoCapture(str(f)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); w = int(cap.get(3)); h = int(cap.get(4))
        k = 0; t = 0.0
        while t < n / fps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps)); ok, fr = cap.read()
            if not ok: break
            if w > h: fr = cv2.rotate(fr, cv2.ROTATE_90_CLOCKWISE)  # videos de WhatsApp: metadatos de rotacion ignorados por OpenCV
            cv2.imwrite(str(out / f"{vid}_{int(t*10):04d}.jpg"), fr); k += 1; t += PASO_S
        filas.append((cdir.name, vid, f.name, round(n / fps, 1), k, w, h))
DST.mkdir(exist_ok=True)
with open(DST / "indice.csv", "w", newline="", encoding="utf-8") as fh:
    w_ = csv.writer(fh); w_.writerow(["clase", "video_id", "archivo", "dur_s", "frames", "w", "h"]); w_.writerows(filas)
for r in filas: print(*r)
print("total", sum(r[4] for r in filas))
