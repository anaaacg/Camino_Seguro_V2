"""Guarda probabilidades de modelos antiguos (exp 6, 9, 11, 12, 13) en validation y validation_nueva, usando el
preprocesado con el que se entrenaron (6,9,11: estirado; 12,13: letterbox). Sin test. Salida: results/experimento_14/old_eN/prob_*.npy"""
import numpy as np, tensorflow as tf
from cs_lib import *

rows = cargar_meta()
PRE = {6: "stretch", 9: "stretch", 11: "stretch", 12: "pad", 13: "pad"}


def cargar(split, mode):
    X = []
    for r in rows:
        if r["split"] != split:
            continue
        im = tf.image.convert_image_dtype(
            tf.io.decode_image(tf.io.read_file(str(ROOT / r["path"])), channels=3, expand_animations=False), tf.float32)
        im = tf.image.resize_with_pad(im, 128, 128, antialias=True) if mode == "pad" else tf.image.resize(im, [128, 128])
        X.append(im.numpy())
    return np.array(X)


for e, mode in PRE.items():
    p = ROOT / "models" / f"experimento_{e}" / "best_model.keras"
    if not p.exists():
        print("falta", p)
        continue
    m = tf.keras.models.load_model(p, compile=False)
    out = ROOT / "results/experimento_14" / f"old_e{e}"
    out.mkdir(parents=True, exist_ok=True)
    for s in ["validation", "validation_nueva"]:
        np.save(out / f"prob_{s}.npy", m.predict(cargar(s, mode), verbose=0, batch_size=64))
    print("ok", e, flush=True)
