"""Libreria comun V2 (experimentos 14+): datos en memoria, grupos de escena, CNN propia desde cero, metricas.
Sin transfer learning. Preprocesado unico: imagen completa estirada a SxS (igual que la app), pixeles 0-1."""
import csv, json, numpy as np, tensorflow as tf
from pathlib import Path
from sklearn.metrics import balanced_accuracy_score, accuracy_score, f1_score, confusion_matrix, classification_report
from tensorflow.keras import layers, regularizers

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "results" / "auditoria"
CLASSES = ["calle", "desnivel", "escalera_baja", "escalera_sube", "libre", "obstaculo"]
PELIGRO = [1, 2, 3, 5]  # desnivel, escaleras, obstaculo
LIBRE = 4


def cargar_meta():
    return list(csv.DictReader(open(A / "grupos.csv", encoding="utf-8")))


def cargar_arrays(S=128, cache=True):
    f = A / f"imgs_{S}.npy"
    rows = cargar_meta()
    if cache and f.exists():
        return rows, np.load(f)
    X = np.zeros((len(rows), S, S, 3), np.uint8)
    for i, r in enumerate(rows):
        im = tf.io.decode_image(tf.io.read_file(str(ROOT / r["path"])), channels=3, expand_animations=False)
        X[i] = tf.cast(tf.round(tf.image.resize(im, [S, S], method="bilinear", antialias=True)), tf.uint8).numpy()
    np.save(f, X)
    return rows, X


def metricas(y, p):
    ba = balanced_accuracy_score(y, p)
    acc = accuracy_score(y, p)
    f1 = f1_score(y, p, labels=range(6), average="macro", zero_division=0)
    peligro = np.isin(y, PELIGRO)
    fn = float(np.mean(p[peligro] == LIBRE)) if peligro.any() else float("nan")
    return dict(ba=ba, acc=acc, f1=f1, peligro_a_libre=fn)


def bootstrap_grupos(y, p, g, n=500, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in ug}
    v = []
    for _ in range(n):
        s = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        v.append(balanced_accuracy_score(y[s], p[s]))
    return np.percentile(v, [2.5, 97.5])


# ---------- augmentation (en tf, sobre batch uint8->float) ----------
def aumentar(x, fuerte=True):
    x = tf.cast(x, tf.float32) / 255.
    b = tf.shape(x)[0]
    S = x.shape[1]
    x = tf.image.random_flip_left_right(x)
    # recorte aleatorio con cambio de escala/aspecto (simula distancia y proporciones de camara)
    esc = tf.random.uniform([b], 0.70, 1.0)
    asp = tf.random.uniform([b], 0.8, 1.25)
    h = tf.minimum(esc * tf.sqrt(asp), 1.0)
    w = tf.minimum(esc / tf.sqrt(asp), 1.0)
    y0 = tf.random.uniform([b]) * (1 - h)
    x0 = tf.random.uniform([b]) * (1 - w)
    boxes = tf.stack([y0, x0, y0 + h, x0 + w], 1)
    x = tf.image.crop_and_resize(x, boxes, tf.range(b), [S, S])
    if fuerte:
        # brillo, contraste, saturacion, tono por canal (cambio de camara / iluminacion)
        x = x * tf.random.uniform([b, 1, 1, 1], 0.7, 1.3) + tf.random.uniform([b, 1, 1, 1], -0.1, 0.1)
        x = x * tf.random.uniform([b, 1, 1, 3], 0.9, 1.1)
        g = tf.reduce_mean(x, -1, keepdims=True)
        x = g + (x - g) * tf.random.uniform([b, 1, 1, 1], 0.6, 1.4)
        # a veces escala de grises (fuerza uso de forma/geometria, no color)
        m = tf.cast(tf.random.uniform([b, 1, 1, 1]) < 0.15, tf.float32)
        x = m * tf.repeat(tf.reduce_mean(x, -1, keepdims=True), 3, -1) + (1 - m) * x
        x = x + tf.random.normal(tf.shape(x), 0, 0.02)
    return tf.clip_by_value(x, 0, 1)


# ---------- modelo ----------
def conv_bn(x, f, k=3, s=1, l2=1e-4):
    x = layers.Conv2D(f, k, strides=s, padding="same", use_bias=False, kernel_initializer="he_normal",
                      kernel_regularizer=regularizers.l2(l2))(x)
    return layers.BatchNormalization(momentum=0.9)(x)


def sep_bn(x, f, s=1, l2=1e-4):
    x = layers.SeparableConv2D(f, 3, strides=s, padding="same", use_bias=False,
                               depthwise_regularizer=regularizers.l2(l2),
                               pointwise_regularizer=regularizers.l2(l2))(x)
    return layers.BatchNormalization(momentum=0.9)(x)


def construir(S=128, ancho=24, drop=0.4, l2=1e-4, aux=True, nombre="cs"):
    """CNN propia ligera desde cero. Cabeza GAP+GMP + salida de 6 clases
    + (opcional) cabeza auxiliar binaria peligro/no-peligro (multitarea)."""
    i = layers.Input((S, S, 3), name="imagen")
    x = conv_bn(i, ancho, 5, 2, l2)
    x = layers.ReLU()(x)
    x = conv_bn(x, ancho, 3, 1, l2)
    x = layers.ReLU()(x)
    x = layers.MaxPool2D()(x)
    for f, s in [(ancho * 2, 1), (ancho * 2, 2), (ancho * 4, 1), (ancho * 4, 2), (ancho * 6, 1)]:
        sc = x
        y = sep_bn(x, f, s, l2)
        y = layers.ReLU()(y)
        y = sep_bn(y, f, 1, l2)
        if s != 1 or sc.shape[-1] != f:
            sc = conv_bn(sc, f, 1, s, l2)
        x = layers.ReLU()(layers.Add()([y, sc]))
    x = layers.SpatialDropout2D(0.1)(x)
    a = layers.GlobalAveragePooling2D()(x)
    m = layers.GlobalMaxPooling2D()(x)
    h = layers.Concatenate()([a, m])
    h = layers.Dropout(drop)(h)
    h = layers.Dense(64, kernel_regularizer=regularizers.l2(l2))(h)
    h = layers.ReLU()(h)
    h = layers.Dropout(drop)(h)
    out = layers.Dense(6, activation="softmax", name="clase")(h)
    if aux:
        pel = layers.Dense(1, activation="sigmoid", name="peligro")(h)
        return tf.keras.Model(i, [out, pel], name=nombre)
    return tf.keras.Model(i, out, name=nombre)


def pesos_muestreo(y, g, gexp=0.5):
    """Peso por muestra = 1/sqrt(tamano del grupo) y equilibrado por clase:
    evita que las secuencias largas de frames casi identicos dominen el entrenamiento."""
    w = np.zeros(len(y), np.float64)
    ug, cnt = np.unique(g, return_counts=True)
    tam = dict(zip(ug, cnt))
    for i in range(len(y)):
        w[i] = 1.0 / (tam[g[i]] ** gexp)
    for c in range(6):
        m = y == c
        if m.any():
            w[m] /= w[m].sum()
    return w / w.sum()


def entrenar(Xtr, ytr, gtr, Xva=None, yva=None, epocas=40, lote=32, lr=2e-3, aux=True, S=128, ancho=24,
             drop=0.4, l2=1e-4, ls=0.1, seed=0, fuerte=True, pasos=None, log_cada=0, mixup=True, gexp=0.5, lote_lr=None):
    tf.keras.utils.set_random_seed(seed)
    m = construir(S, ancho, drop, l2, aux)
    n = len(ytr)
    pasos = pasos or max(1, n // lote)
    sched = tf.keras.optimizers.schedules.CosineDecay(lr, epocas * pasos, alpha=0.02)
    opt = tf.keras.optimizers.AdamW(sched, weight_decay=1e-3, clipnorm=1.0)
    if aux:
        m.compile(opt, loss={"clase": tf.keras.losses.CategoricalCrossentropy(label_smoothing=ls),
                             "peligro": "binary_crossentropy"}, loss_weights={"clase": 1.0, "peligro": 0.3})
    else:
        m.compile(opt, loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=ls))
    w = pesos_muestreo(ytr, gtr, gexp)
    rng = np.random.default_rng(seed)
    pel_tr = np.isin(ytr, PELIGRO).astype(np.float32)
    hist = []
    for ep in range(epocas):
        idx = rng.choice(n, size=pasos * lote, p=w)
        for k in range(pasos):
            b = idx[k * lote:(k + 1) * lote]
            xb = aumentar(Xtr[b], fuerte)
            yb = tf.one_hot(ytr[b], 6)
            pb = pel_tr[b]
            if mixup and rng.random() < 0.5:
                lam = float(rng.beta(0.3, 0.3))
                p = rng.permutation(len(b))
                xb = lam * xb + (1 - lam) * tf.gather(xb, p)
                yb = lam * yb + (1 - lam) * tf.gather(yb, p)
                pb = lam * pel_tr[b] + (1 - lam) * pel_tr[b][p]
            if aux:
                m.train_on_batch(xb, {"clase": yb, "peligro": pb})
            else:
                m.train_on_batch(xb, yb)
        if Xva is not None and log_cada and (ep + 1) % log_cada == 0:
            p = predecir(m, Xva)
            hist.append((ep + 1, balanced_accuracy_score(yva, p.argmax(1))))
            print(f"  ep{ep+1} val BA={hist[-1][1]*100:.1f}", flush=True)
    return m, hist


def predecir(m, X, tta=False):
    def f(x):
        o = m.predict(x, verbose=0, batch_size=128)
        return o[0] if isinstance(o, list) else o
    x = X.astype(np.float32) / 255.
    p = f(x)
    if tta:
        p = (p + f(x[:, :, ::-1])) / 2
    return p
