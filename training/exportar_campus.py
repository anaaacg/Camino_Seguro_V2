"""Exporta el ensemble final (5 semillas exp15, entrenadas con todo) a app/modelo_web/fin/f_sN/ (formato TF.js layers-model)
y genera entradas/salidas de referencia en results/verificacion_tfjs/ para node training/verificar_final.js."""
import os, json, csv, shutil
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import numpy as np
import tensorflow as tf
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "app" / "modelo_web" / "campus"
VERIF = ROOT / "results" / "verificacion_tfjs"
SEMILLAS = [1, 2, 3, 4, 5]
DEST.mkdir(parents=True, exist_ok=True)
VERIF.mkdir(parents=True, exist_ok=True)


def limpiar(o):
    """Quita regularizadores (solo entrenamiento) y convierte SpatialDropout2D en Dropout (identidad en inferencia)."""
    if isinstance(o, dict):
        o = {k: (None if k.endswith("_regularizer") else limpiar(v)) for k, v in o.items()}
        if o.get("class_name") == "SpatialDropout2D":
            o["class_name"] = "Dropout"
            o["config"] = {k: v for k, v in o["config"].items() if k in ("name", "trainable", "dtype", "rate", "noise_shape", "seed")}
        return o
    if isinstance(o, list):
        return [limpiar(v) for v in o]
    return o


rows = list(csv.DictReader(open(ROOT / "results/auditoria/grupos.csv", encoding="utf-8")))
X = np.load(ROOT / "results/auditoria/imgs_pad_128.npy")
idx = np.arange(len(rows))[::127][:24]
xin = (X[idx].astype(np.float32) / 255.).astype("<f4")
xin.tofile(VERIF / "campus_in.bin")
salidas = []
for s in SEMILLAS:
    m = tf.keras.models.load_model(ROOT / "models/experimento_15" / f"k_s{s}.keras", compile=False)
    d = DEST / f"k_s{s}"
    d.mkdir(exist_ok=True)
    pesos, total = [], 0
    with open(d / "group1-shard1of1.bin", "wb") as f:
        for layer in m.layers:
            for w in layer.weights:
                v = w.numpy().astype("<f4")
                pesos.append({"name": w.name.split(":")[0], "shape": list(v.shape), "dtype": "float32"})
                f.write(v.tobytes()); total += v.size
    assert total == m.count_params() and len({p["name"] for p in pesos}) == len(pesos)
    json.dump({"format": "layers-model", "generatedBy": "keras", "convertedBy": "CaminoSeguro exportar_final",
               "modelTopology": limpiar(json.loads(m.to_json())),
               "weightsManifest": [{"paths": ["group1-shard1of1.bin"], "weights": pesos}]},
              open(d / "model.json", "w", encoding="utf-8"))
    salidas.append(m.predict(xin, verbose=0))
    print("exportado k_s%d params=%d" % (s, total), flush=True)
np.array(salidas, "<f4").tofile(VERIF / "campus_out.bin")   # [5, 24, 6]
shutil.copy2(ROOT / "models" / "experimento_12" / "classes.json", DEST / "classes.json")
json.dump({"semillas": SEMILLAS, "preprocesado": "letterbox 128 (resize_with_pad), 0-1", "pesos": "iguales",
           "entrenado_con": "todo el material propio + externas + 14 escaleras + todos los fotogramas de videos_universidad (sin medicion independiente)"}, open(DEST / "ensemble.json", "w"), indent=2)
