"""Genera entradas (imagen reducida a 256 px como lo haria el canvas) y la referencia Python del ensemble 6+11+12."""
import os, csv, json, numpy as np, tensorflow as tf
from PIL import Image
from pathlib import Path
from cs_lib import ROOT
rows = list(csv.DictReader(open(ROOT / "results/auditoria/grupos.csv", encoding="utf-8")))
sel = [r for r in rows if r["split"] == "validation"][::19][:30] + [r for r in rows if r["split"] == "validation_nueva"][::3][:30]
V = ROOT / "results/verificacion_tfjs"
meta = []; blob = bytearray(); ref = []
mods = {e: tf.keras.models.load_model(ROOT / f"models/experimento_{e}/best_model.keras", compile=False) for e in (6, 11, 12)}
for r in sel:
    im = Image.open(ROOT / r["path"]).convert("RGB")
    w, h = im.size; e = 256 / max(w, h)
    small = np.array(im.resize((max(1, round(w * e)), max(1, round(h * e))), Image.BILINEAR))   # aprox. canvas
    meta.append(list(small.shape)); blob += small.tobytes()
    x = tf.image.convert_image_dtype(np.array(im), tf.float32)
    st = tf.image.resize(x, [128, 128])[None]; pd = tf.image.resize_with_pad(x, 128, 128, antialias=True)[None]
    p = (mods[6].predict(st, verbose=0) + mods[11].predict(st, verbose=0) + mods[12].predict(pd, verbose=0)) / 3
    ref.append(p[0])
(V / "app_in.bin").write_bytes(bytes(blob)); json.dump(meta, open(V / "app_meta.json", "w"))
np.array(ref, "<f4").tofile(V / "app_ref.bin"); print("n", len(sel))
