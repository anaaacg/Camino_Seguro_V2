"""Exporta el ensemble (exp 6, 11, 12) a TensorFlow.js en app/modelo_web/ens/eN/ y genera datos de verificacion.
Mismo formato que exportar_modelo.py (layers-model, un solo shard) pero valido tambien para modelos funcionales con BN.
No toca app/modelo_web/model.json (modelo antiguo del experimento 4)."""
import os, json, shutil
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "app" / "modelo_web" / "ens"
VERIF = ROOT / "results" / "verificacion_tfjs"
EXPS = {6: "stretch", 11: "stretch", 12: "pad"}   # preprocesado con el que se entreno cada uno
DEST.mkdir(parents=True, exist_ok=True)
VERIF.mkdir(parents=True, exist_ok=True)

# entradas de verificacion: 12 imagenes de validation preprocesadas como en entrenamiento
import csv
rows = list(csv.DictReader(open(ROOT / "results/auditoria/grupos.csv", encoding="utf-8")))
val = [r for r in rows if r["split"] == "validation"][::48][:12]


def cargar(r, modo):
    im = tf.image.convert_image_dtype(tf.io.decode_image(tf.io.read_file(str(ROOT / r["path"])), channels=3, expand_animations=False), tf.float32)
    im = tf.image.resize_with_pad(im, 128, 128, antialias=True) if modo == "pad" else tf.image.resize(im, [128, 128])
    return im.numpy()


def sin_regularizadores(o):
    """Los regularizadores solo afectan al entrenamiento; tf.js no conoce 'L2' de Keras 2.15."""
    if isinstance(o, dict):
        o = {k: (None if k.endswith("_regularizer") else sin_regularizadores(v)) for k, v in o.items()}
        if o.get("class_name") == "SpatialDropout2D":   # en inferencia es la identidad, igual que Dropout
            o["class_name"] = "Dropout"
            o["config"] = {k: v for k, v in o["config"].items() if k in ("name", "trainable", "dtype", "rate", "noise_shape", "seed")}
        return o
    if isinstance(o, list):
        return [sin_regularizadores(v) for v in o]
    return o


meta = {}
for e, modo in EXPS.items():
    m = tf.keras.models.load_model(ROOT / "models" / f"experimento_{e}" / "best_model.keras", compile=False)
    d = DEST / f"e{e}"
    d.mkdir(exist_ok=True)
    pesos, total = [], 0
    with open(d / "group1-shard1of1.bin", "wb") as f:
        for layer in m.layers:
            for w in layer.weights:
                v = w.numpy().astype("<f4")
                pesos.append({"name": w.name.split(":")[0], "shape": list(v.shape), "dtype": "float32"})
                f.write(v.tobytes())
                total += v.size
    assert total == m.count_params()
    assert len({p["name"] for p in pesos}) == len(pesos), "nombres de pesos duplicados"
    json.dump({"format": "layers-model", "generatedBy": "keras", "convertedBy": "CaminoSeguro exportar_ensemble",
               "modelTopology": sin_regularizadores(json.loads(m.to_json())),
               "weightsManifest": [{"paths": ["group1-shard1of1.bin"], "weights": pesos}]},
              open(d / "model.json", "w", encoding="utf-8"))
    X = np.stack([cargar(r, modo) for r in val]).astype("<f4")
    X.tofile(VERIF / f"in_e{e}.bin")
    m.predict(X, verbose=0).astype("<f4").tofile(VERIF / f"out_e{e}.bin")
    meta[e] = {"modo": modo, "n": len(val), "kb": round(sum(p.stat().st_size for p in d.iterdir()) / 1024)}
    print("exportado", e, meta[e], flush=True)
shutil.copy2(ROOT / "models" / "experimento_12" / "classes.json", DEST / "classes.json")
json.dump({"modelos": {str(k): v for k, v in meta.items()}, "pesos": "iguales", "clases": json.load(open(DEST / "classes.json"))},
          open(DEST / "ensemble.json", "w"), indent=2)
