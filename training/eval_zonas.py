"""Valida la idea 'por donde pasar': clasifica 3 recortes (izq/centro/der) de cada fotograma de los clips RETENIDOS (SOLO_TEST) con los modelos v2_s* (que no los vieron).
Metrica: en fotogramas 'libre', % de zonas predichas libre (si es bajo, 'paso libre' daria falsas alarmas); en fotogramas de peligro, % donde alguna zona avisa peligro y % de zonas libres (zonas 'libres' en
escenas peligrosas = posibles falsas seguridades). No hay verdad-terreno de lado (izq/der): eso exige clips grabados con el obstaculo a un lado."""
import os, csv, numpy as np, tensorflow as tf
from cs_lib import ROOT, CLASSES, PELIGRO, LIBRE
FR = ROOT / "videos_frames"; S = 128
sp = {r["video_id"]: r["split"] for r in csv.DictReader(open(ROOT / "results/auditoria/videos_split.csv"))}
imgs = []
for c, cl in enumerate(CLASSES):
    for f in sorted((FR / cl).glob("*.jpg")):
        if sp[f.name.rsplit("_", 1)[0]] == "test": imgs.append((c, tf.image.convert_image_dtype(tf.io.decode_image(tf.io.read_file(str(f)), channels=3), tf.float32)))
ms = [tf.keras.models.load_model(ROOT / f"models/experimento_15/v2_s{s}.keras", compile=False) for s in range(1, 6)]
def pred(X): return np.mean([m.predict(np.array(X), verbose=0) for m in ms], 0)
def esquema(nombre, cajas, pad):
    Z, Y = [], []
    for c, im in imgs:
        h, w = im.shape[0], im.shape[1]
        for (y0, y1, x0, x1) in cajas:
            r = im[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
            Z.append(tf.image.resize_with_pad(r, S, S, antialias=True).numpy() if pad else tf.image.resize(r, [S, S], antialias=True).numpy()); Y.append(c)
    P = pred(Z).argmax(1).reshape(len(imgs), 3); y = np.array([c for c, _ in imgs])
    lib = y == LIBRE; pel = np.isin(y, PELIGRO)
    print(f"{nombre:34s} libre: zonas libre {np.mean(P[lib] == LIBRE):.2f} | peligro: alguna zona avisa {np.mean((P[pel] != LIBRE).any(1)):.2f}, zonas 'libre' {np.mean(P[pel] == LIBRE):.2f}")
T = [(0, 1, 0, 1/3), (0, 1, 1/3, 2/3), (0, 1, 2/3, 1)]
W = [(.3, 1, 0, .55), (.3, 1, .225, .775), (.3, 1, .45, 1)]
esquema("actual app: tercios, estirados", T, False)
esquema("tercios, letterbox", T, True)
esquema("ventanas anchas inferiores, estir.", W, False)
esquema("ventanas anchas inferiores, letterbox", W, True)
