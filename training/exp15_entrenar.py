"""Experimento 15: receta y arquitectura del exp 12 (CNN residual propia, desde cero, letterbox, mixup, AdamW, muestreo equilibrado)
con EPOCAS FIJAS (sin elegir checkpoint con validacion) y splits de entrenamiento configurables.
  Prueba rapida:  TAG=a_sin_test TRAIN_SPLITS=train,validation,validation_nueva  -> se mide en test
  Modelo final:   TAG=b_todo     TRAIN_SPLITS=train,validation,validation_nueva,test -> sin medicion independiente
Salida: models/experimento_15/<TAG>.keras, results/experimento_15/<TAG>/ (probabilidades y resumen). No toca nada anterior."""
import os, json, time
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, regularizers
from cs_lib import ROOT, A, CLASSES, PELIGRO, cargar_meta, metricas, bootstrap_grupos

TAG = os.environ.get("TAG", "a_sin_test")
TRAIN_SPLITS = os.environ.get("TRAIN_SPLITS", "train,validation,validation_nueva").split(",")
EPOCAS = int(os.environ.get("EPOCAS", 40))
SEED = int(os.environ.get("SEED", 42))
BATCH, LR, WD, L2, S = 24, 5e-4, 1e-4, 5e-5, 128
tf.keras.utils.set_random_seed(SEED)
OUT = ROOT / "results" / "experimento_15" / TAG
OUT.mkdir(parents=True, exist_ok=True)
(ROOT / "models" / "experimento_15").mkdir(parents=True, exist_ok=True)

rows = cargar_meta()
y = np.array([int(r["label"]) for r in rows]); sp = np.array([r["split"] for r in rows]); g = np.array([int(r["grupo"]) for r in rows])
cache = A / "imgs_pad_128.npy"
if cache.exists():
    X = np.load(cache)
else:
    X = np.zeros((len(rows), S, S, 3), np.uint8)
    for i, r in enumerate(rows):
        im = tf.image.convert_image_dtype(tf.io.decode_image(tf.io.read_file(str(ROOT / r["path"])), channels=3, expand_animations=False), tf.float32)
        X[i] = np.round(tf.image.resize_with_pad(im, S, S, antialias=True).numpy() * 255).astype(np.uint8)
    np.save(cache, X)

tr = np.isin(sp, TRAIN_SPLITS)
if os.environ.get("SIN_EXTERNAL"):   # alcance campus: excluye imagenes de Wikimedia
    tr &= np.array(["external_" not in r["path"] for r in rows])
    print("sin external:", int(tr.sum()), flush=True)
Xtr, ytr = X[tr], y[tr]
EXTRA = os.environ.get("EXTRA")   # p.ej. EXTRA=extra_8 -> results/auditoria/extra_8.csv (imagenes externas adicionales: path,label,fuente)
if EXTRA:
    import csv as _csv
    ex = list(_csv.DictReader(open(A / f"{EXTRA}.csv", encoding="utf-8")))
    XE = np.zeros((len(ex), S, S, 3), np.uint8)
    for k, r in enumerate(ex):
        im = tf.image.convert_image_dtype(tf.io.decode_image(tf.io.read_file(str(ROOT / r["path"])), channels=3, expand_animations=False), tf.float32)
        XE[k] = np.round(tf.image.resize_with_pad(im, S, S, antialias=True).numpy() * 255).astype(np.uint8)
    Xtr = np.concatenate([Xtr, XE]); ytr = np.concatenate([ytr, np.array([int(r["label"]) for r in ex])])
    print("extras externos:", len(ex), flush=True)
print("entrenando con", TRAIN_SPLITS, len(ytr), "imagenes", np.bincount(ytr), flush=True)

# --- datos: muestreo equilibrado por clase + augmentation + mixup (como exp 12) ---
dss = []
for c in range(6):
    d = tf.data.Dataset.from_tensor_slices(Xtr[ytr == c]).shuffle(int((ytr == c).sum()), seed=SEED + c, reshuffle_each_iteration=True).repeat()
    dss.append(d.map(lambda x, c=c: (tf.cast(x, tf.float32) / 255., tf.one_hot(c, 6))))
ds = tf.data.Dataset.sample_from_datasets(dss, weights=[1 / 6] * 6, seed=SEED).batch(BATCH, drop_remainder=True)
aug = tf.keras.Sequential([
    layers.RandomFlip("horizontal"), layers.RandomRotation(0.025, fill_mode="reflect"),
    layers.RandomTranslation(0.04, 0.06, fill_mode="reflect"), layers.RandomZoom((-0.08, 0.08), (-0.08, 0.08), fill_mode="reflect"),
    layers.RandomContrast(0.2), layers.RandomBrightness(0.12, value_range=(0, 1)), layers.GaussianNoise(0.015)])


def mixup(x, yy):
    b = tf.shape(x)[0]
    lam = tf.random.gamma([b], 0.2); lam = lam / (lam + tf.random.gamma([b], 0.2) + 1e-8)
    p = tf.random.shuffle(tf.range(b))
    lx = tf.reshape(lam, [-1, 1, 1, 1]); ly = tf.reshape(lam, [-1, 1])
    return lx * x + (1 - lx) * tf.gather(x, p), ly * yy + (1 - ly) * tf.gather(yy, p)


def prep(x, yy):
    x = tf.clip_by_value(aug(x, training=True), 0, 1)
    return tf.cond(tf.random.uniform([]) < 0.5, lambda: mixup(x, yy), lambda: (x, yy))


ds = ds.map(prep, num_parallel_calls=tf.data.AUTOTUNE).prefetch(tf.data.AUTOTUNE)


# --- arquitectura identica a train.py (exp 12); BatchNorm con momentum 0.9 (corrige el desfase de estadisticas moviles) ---
def conv_bn(x, f, k=3, s=1):
    x = layers.Conv2D(f, k, strides=s, padding="same", use_bias=False, kernel_initializer="he_normal", kernel_regularizer=regularizers.l2(L2))(x)
    return layers.BatchNormalization(momentum=0.9)(x)


def residual(x, f, s=1):
    sc = x
    x = layers.ReLU()(conv_bn(x, f, 3, s)); x = conv_bn(x, f, 3, 1)
    if s != 1 or sc.shape[-1] != f:
        sc = conv_bn(sc, f, 1, s)
    return layers.ReLU()(layers.Add()([x, sc]))


i = layers.Input((S, S, 3), name="imagen")
x = layers.ReLU()(conv_bn(i, 16, 5, 2)); x = layers.MaxPooling2D(2)(x)
x = residual(x, 16); x = residual(x, 32, 2); x = layers.SpatialDropout2D(0.08)(x)
x = residual(x, 64, 2); x = layers.SpatialDropout2D(0.12)(x); x = residual(x, 96, 1)
x = layers.Flatten()(layers.AveragePooling2D(4)(x))
x = layers.Dense(64, use_bias=False, kernel_initializer="he_normal", kernel_regularizer=regularizers.l2(L2))(x)
x = layers.Dropout(0.35)(layers.ReLU()(layers.BatchNormalization(momentum=0.9)(x)))
m = tf.keras.Model(i, layers.Dense(6, activation="softmax", name="clasificacion")(x), name=f"CaminoSeguro_Residual_{TAG}")
pasos = len(ytr) // BATCH
m.compile(tf.keras.optimizers.AdamW(LR, weight_decay=WD, clipnorm=1.0), loss=tf.keras.losses.CategoricalCrossentropy(),
          metrics=["accuracy"])
t = time.time()
hist = m.fit(ds, steps_per_epoch=pasos, epochs=EPOCAS, verbose=0,
             callbacks=[tf.keras.callbacks.LambdaCallback(on_epoch_end=lambda e, l: print(f"  ep{e+1} loss={l['loss']:.3f}", flush=True) if (e + 1) % 10 == 0 else None)])
m.save(ROOT / "models" / "experimento_15" / f"{TAG}.keras")
res = {"tag": TAG, "train_splits": TRAIN_SPLITS, "epocas": EPOCAS, "segundos": round(time.time() - t), "params": int(m.count_params())}
for s in ["train", "validation", "validation_nueva", "test"]:
    mask = sp == s
    p = m.predict(X[mask].astype(np.float32) / 255., verbose=0, batch_size=128)
    np.save(OUT / f"prob_{s}.npy", p)
    mt = metricas(y[mask], p.argmax(1))
    if s not in TRAIN_SPLITS:
        ic = bootstrap_grupos(y[mask], p.argmax(1), g[mask], n=300); mt["ic95_ba"] = [float(ic[0]), float(ic[1])]
    mt["entrenado_con_este_split"] = s in TRAIN_SPLITS
    res[s] = mt
    print(s, "(visto en entrenamiento)" if s in TRAIN_SPLITS else "(INDEPENDIENTE)", {k: round(v, 3) for k, v in mt.items() if isinstance(v, float)}, flush=True)
json.dump(res, open(OUT / "resumen.json", "w"), indent=2)
