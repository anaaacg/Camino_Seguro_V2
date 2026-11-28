"""Prueba independiente del campus: fotogramas de videos_universidad (videos_frames/<clase>/<video>_*.jpg), letterbox 128 como en entrenamiento.
Uso: python eval_videos.py tag1 tag2 ...   (rutas relativas a models/, p.ej. experimento_15/f_s1)  -> ensemble (media de probs) + cada modelo."""
import sys, json
import numpy as np, tensorflow as tf
from pathlib import Path
from sklearn.metrics import confusion_matrix
from cs_lib import ROOT, CLASSES, metricas, bootstrap_grupos
FR = ROOT / "videos_frames"; S = 128
def cargar():
    X, y, g = [], [], []
    for c, cl in enumerate(CLASSES):
        for f in sorted((FR / cl).glob("*.jpg")):
            im = tf.image.convert_image_dtype(tf.io.decode_image(tf.io.read_file(str(f)), channels=3), tf.float32)
            X.append(np.round(tf.image.resize_with_pad(im, S, S, antialias=True).numpy() * 255).astype(np.uint8)); y.append(c); g.append(f.name.rsplit("_", 1)[0])
    X, y, g = np.array(X), np.array(y), np.array(g)
    import os, csv
    if os.environ.get("SOLO_TEST"):   # excluye clips usados en entrenamiento o de separacion
        sp = {r["video_id"]: r["split"] for r in csv.DictReader(open(ROOT / "results/auditoria/videos_split.csv"))}
        k = np.array([sp[v] == "test" for v in g]); X, y, g = X[k], y[k], g[k]
    return X, y, g
def informe(nombre, y, P, g):
    p = P.argmax(1); m = metricas(y, p); gi = np.unique(g, return_inverse=True)[1]
    ic = bootstrap_grupos(y, p, gi, n=300)
    # voto por clip
    vc = [np.bincount(p[g == k], minlength=6).argmax() for k in np.unique(g)]; yc = [y[g == k][0] for k in np.unique(g)]
    print(f"{nombre:28s} BA={m['ba']:.3f} [{ic[0]:.2f}-{ic[1]:.2f}] acc={m['acc']:.3f} F1={m['f1']:.3f} peligro->libre={m['peligro_a_libre']:.3f} acc_clip={np.mean(np.array(vc)==np.array(yc)):.3f}")
    return p
if __name__ == "__main__":
    X, y, g = cargar(); print("frames", len(y), np.bincount(y, minlength=6), "clips", len(np.unique(g)))
    Xf = X.astype(np.float32) / 255.; Ps = []
    for t in sys.argv[1:]:
        m = tf.keras.models.load_model(ROOT / "models" / f"{t}.keras", compile=False); P = m.predict(Xf, verbose=0); Ps.append(P); informe(t, y, P, g)
    if len(Ps) > 1:
        P = np.mean(Ps, 0); p = informe("ENSEMBLE", y, P, g)
        print(CLASSES); print(confusion_matrix(y, p, labels=range(6)))
