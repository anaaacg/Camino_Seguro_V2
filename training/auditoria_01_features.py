"""Auditoria 01: extrae miniaturas, pHash, EXIF y dimensiones de dataset_experimento_11.
Salida: results/auditoria/meta.csv y feats.npz (no modifica nada existente)."""
from pathlib import Path
import numpy as np, cv2, csv
from PIL import Image, ExifTags

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "dataset_experimento_11"
OUT = ROOT / "results" / "auditoria"; OUT.mkdir(parents=True, exist_ok=True)
CLASSES = ["calle","desnivel","escalera_baja","escalera_sube","libre","obstaculo"]
SPLITS = ["train","validation","validation_nueva","test"]
EXIF_TAGS = {v:k for k,v in ExifTags.TAGS.items()}

def phash(g):
    d = cv2.resize(g,(32,32),interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(d)[:8,:8]
    return (dct > np.median(dct[1:].ravel() if False else dct)).flatten()

rows, thumbs, hogs = [], [], []
hog = cv2.HOGDescriptor((64,64),(16,16),(8,8),(8,8),9)
for s in SPLITS:
    for ci,c in enumerate(CLASSES):
        for p in sorted((DS/s/c).glob("*")):
            if p.suffix.lower() not in (".jpg",".jpeg",".png",".webp",".bmp"): continue
            try:
                im = Image.open(p); w,h = im.size
                ex = im.getexif(); dt = ex.get(306) or ""; model = ex.get(272) or ""; ori = ex.get(274) or ""
                try: dt2 = im.getexif().get_ifd(0x8769).get(36867,"")
                except Exception: dt2 = ""
                im = im.convert("RGB")
            except Exception as e:
                print("ERR",p,e); continue
            a = np.array(im)
            t = cv2.resize(a,(32,32),interpolation=cv2.INTER_AREA)
            g = cv2.cvtColor(cv2.resize(a,(64,64),interpolation=cv2.INTER_AREA),cv2.COLOR_RGB2GRAY)
            ph = phash(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY))
            src = "original" if p.name.startswith("original") else "nueva" if p.name.startswith("nueva") else "external" if p.name.startswith("external") else "numerico"
            rows.append(dict(split=s,clase=c,label=ci,file=p.name,path=str(p.relative_to(ROOT)),w=w,h=h,
                             src=src,exif_dt=dt2 or dt,exif_model=model,exif_ori=ori,size=p.stat().st_size,
                             phash="".join("1" if b else "0" for b in ph)))
            thumbs.append(t); hogs.append(hog.compute(g).ravel())
np.savez_compressed(OUT/"feats.npz",thumbs=np.array(thumbs),hog=np.array(hogs))
with open(OUT/"meta.csv","w",newline="",encoding="utf-8") as f:
    w = csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows),"imagenes")
