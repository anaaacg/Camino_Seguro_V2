import os
import json
import math
import numpy as np
import tensorflow as tf
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score,
    ConfusionMatrixDisplay
)

from tensorflow.keras import layers
from tensorflow.keras import regularizers


# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "dataset_experimento_11"

MODELS = ROOT / "models" / "experimento_12"

RESULTS = ROOT / "results" / "experimento_12"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 128
BATCH_SIZE = 24
EPOCHS = 100
LEARNING_RATE = 0.0005
WEIGHT_DECAY = 0.0001
L2 = 0.00005
SEED = 42

CLASSES = [
    "calle",
    "desnivel",
    "escalera_baja",
    "escalera_sube",
    "libre",
    "obstaculo"
]

N_CLASSES = len(CLASSES)

tf.keras.utils.set_random_seed(SEED)

AUTOTUNE = tf.data.AUTOTUNE

EXTENSIONES = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".webp"
}


# ==========================================
# 2. RECOPILAR IMAGENES
# ==========================================

def recopilar(carpeta):

    rutas = []
    etiquetas = []

    for i, clase in enumerate(CLASSES):

        directorio = DATASET / carpeta / clase

        archivos = sorted([

            p for p in directorio.rglob("*")

            if p.is_file()

            and p.suffix.lower() in EXTENSIONES

        ])

        rutas.extend(
            [str(p) for p in archivos]
        )

        etiquetas.extend(
            [i] * len(archivos)
        )

    return (
        np.array(rutas),
        np.array(etiquetas, dtype=np.int32)
    )


rutas_train, labels_train = recopilar("train")

rutas_val, labels_val = recopilar("validation")

rutas_nueva, labels_nueva = recopilar(
    "validation_nueva"
)

assert len(rutas_train) == 1704
assert len(rutas_val) == 571
assert len(rutas_nueva) == 113

print("\nDATASET CARGADO")

print("Train:", len(rutas_train))
print("Validacion original:", len(rutas_val))
print("Validacion nueva:", len(rutas_nueva))

print("\nDistribucion por clase:")

for i, clase in enumerate(CLASSES):

    print(
        f"{clase:20s} "
        f"Train={np.sum(labels_train == i):4d} "
        f"Val={np.sum(labels_val == i):4d} "
        f"Nueva={np.sum(labels_nueva == i):4d}"
    )


# ==========================================
# 3. PREPROCESAMIENTO
# CONSERVAR PROPORCIONES
# ==========================================

def cargar_imagen(ruta, etiqueta):

    archivo = tf.io.read_file(ruta)

    imagen = tf.io.decode_image(

        archivo,

        channels=3,

        expand_animations=False

    )

    imagen.set_shape([None, None, 3])

    imagen = tf.image.convert_image_dtype(
        imagen,
        tf.float32
    )

    # Evitar deformar fotografias verticales.
    # Conservamos toda la escena.

    imagen = tf.image.resize_with_pad(

        imagen,

        IMG_SIZE,

        IMG_SIZE,

        antialias=True

    )

    imagen.set_shape(
        [IMG_SIZE, IMG_SIZE, 3]
    )

    etiqueta = tf.one_hot(
        etiqueta,
        N_CLASSES
    )

    return imagen, etiqueta


# ==========================================
# 4. MUESTREO EQUILIBRADO
# ==========================================

datasets_clases = []

for i in range(N_CLASSES):

    mascara = labels_train == i

    rutas = rutas_train[mascara]

    etiquetas = labels_train[mascara]

    assert len(rutas) > 0

    ds = tf.data.Dataset.from_tensor_slices(
        (rutas, etiquetas)
    )

    ds = ds.shuffle(

        len(rutas),

        seed=SEED + i,

        reshuffle_each_iteration=True

    )

    ds = ds.repeat()

    datasets_clases.append(ds)


# Cada clase tiene igual probabilidad de
# proporcionar ejemplos al entrenamiento.

train_ds = tf.data.Dataset.sample_from_datasets(

    datasets_clases,

    weights=[1.0 / N_CLASSES] * N_CLASSES,

    seed=SEED

)

train_ds = train_ds.map(

    cargar_imagen,

    num_parallel_calls=AUTOTUNE

)

train_ds = train_ds.batch(

    BATCH_SIZE,

    drop_remainder=True

)


# ==========================================
# 5. DATA AUGMENTATION AVANZADO
# ==========================================

augmentation = tf.keras.Sequential([

    layers.RandomFlip(
        "horizontal"
    ),

    layers.RandomRotation(
        factor=0.025,
        fill_mode="reflect"
    ),

    layers.RandomTranslation(
        height_factor=0.04,
        width_factor=0.06,
        fill_mode="reflect"
    ),

    layers.RandomZoom(
        height_factor=(-0.08, 0.08),
        width_factor=(-0.08, 0.08),
        fill_mode="reflect"
    ),

    layers.RandomContrast(
        factor=0.20
    ),

    layers.RandomBrightness(
        factor=0.12,
        value_range=(0.0, 1.0)
    ),

    layers.GaussianNoise(
        0.015
    )

], name="augmentation")


# ==========================================
# 6. MIXUP
# ==========================================

def mixup(imagenes, etiquetas):

    batch = tf.shape(imagenes)[0]

    alpha = 0.2

    g1 = tf.random.gamma(
        [batch],
        alpha
    )

    g2 = tf.random.gamma(
        [batch],
        alpha
    )

    lam = g1 / (g1 + g2 + 1e-8)

    indices = tf.random.shuffle(
        tf.range(batch)
    )

    imagenes2 = tf.gather(
        imagenes,
        indices
    )

    etiquetas2 = tf.gather(
        etiquetas,
        indices
    )

    lam_x = tf.reshape(
        lam,
        [-1, 1, 1, 1]
    )

    lam_y = tf.reshape(
        lam,
        [-1, 1]
    )

    imagenes_finales = (

        lam_x * imagenes

        +

        (1.0 - lam_x) * imagenes2

    )

    etiquetas_finales = (

        lam_y * etiquetas

        +

        (1.0 - lam_y) * etiquetas2

    )

    return imagenes_finales, etiquetas_finales


def preparar_train(imagenes, etiquetas):

    imagenes = augmentation(
        imagenes,
        training=True
    )

    imagenes = tf.clip_by_value(

        imagenes,

        0.0,

        1.0

    )

    # MixUp en aproximadamente la mitad
    # de los batches.

    return tf.cond(

        tf.random.uniform([]) < 0.5,

        lambda: mixup(
            imagenes,
            etiquetas
        ),

        lambda: (
            imagenes,
            etiquetas
        )

    )


train_ds = train_ds.map(

    preparar_train,

    num_parallel_calls=AUTOTUNE

).prefetch(AUTOTUNE)


STEPS_PER_EPOCH = math.ceil(

    len(rutas_train) / BATCH_SIZE

)


# ==========================================
# 7. DATASETS DE VALIDACION
# ==========================================

def crear_validacion(rutas, etiquetas):

    ds = tf.data.Dataset.from_tensor_slices(

        (rutas, etiquetas)

    )

    ds = ds.map(

        cargar_imagen,

        num_parallel_calls=AUTOTUNE

    )

    ds = ds.batch(BATCH_SIZE)

    ds = ds.cache()

    ds = ds.prefetch(AUTOTUNE)

    return ds


val_ds = crear_validacion(

    rutas_val,

    labels_val

)

val_nueva_ds = crear_validacion(

    rutas_nueva,

    labels_nueva

)

train_eval_ds = crear_validacion(

    rutas_train,

    labels_train

)


# ==========================================
# 8. CAPA CONVOLUCIONAL NORMALIZADA
# ==========================================

def conv_bn(x, filtros, kernel=3, stride=1):

    x = layers.Conv2D(

        filtros,

        kernel_size=kernel,

        strides=stride,

        padding="same",

        use_bias=False,

        kernel_initializer="he_normal",

        kernel_regularizer=regularizers.l2(L2)

    )(x)

    x = layers.BatchNormalization()(x)

    return x


# ==========================================
# 9. BLOQUE RESIDUAL
# ==========================================

def bloque_residual(x, filtros, stride=1):

    shortcut = x

    x = conv_bn(

        x,

        filtros,

        kernel=3,

        stride=stride

    )

    x = layers.ReLU()(x)

    x = conv_bn(

        x,

        filtros,

        kernel=3,

        stride=1

    )

    # Ajustar dimensiones si es necesario.

    if (

        stride != 1

        or shortcut.shape[-1] != filtros

    ):

        shortcut = conv_bn(

            shortcut,

            filtros,

            kernel=1,

            stride=stride

        )

    x = layers.Add()([

        x,

        shortcut

    ])

    x = layers.ReLU()(x)

    return x


# ==========================================
# 10. CNN RESIDUAL PROPIA
# ==========================================

entrada = layers.Input(

    shape=(IMG_SIZE, IMG_SIZE, 3),

    name="imagen"

)

# 128x128 -> 64x64

x = conv_bn(

    entrada,

    filtros=16,

    kernel=5,

    stride=2

)

x = layers.ReLU()(x)

# 64x64 -> 32x32

x = layers.MaxPooling2D(

    pool_size=2

)(x)

# BLOQUE RESIDUAL 1

x = bloque_residual(

    x,

    filtros=16

)

# BLOQUE RESIDUAL 2
# 32x32 -> 16x16

x = bloque_residual(

    x,

    filtros=32,

    stride=2

)

x = layers.SpatialDropout2D(
    0.08
)(x)

# BLOQUE RESIDUAL 3
# 16x16 -> 8x8

x = bloque_residual(

    x,

    filtros=64,

    stride=2

)

x = layers.SpatialDropout2D(
    0.12
)(x)

# BLOQUE RESIDUAL 4

x = bloque_residual(

    x,

    filtros=96,

    stride=1

)

# Reducir 8x8 a 2x2.
# Conservamos informacion espacial basica
# sin generar cientos de miles de pesos.

x = layers.AveragePooling2D(

    pool_size=(4, 4)

)(x)

x = layers.Flatten()(x)

x = layers.Dense(

    64,

    use_bias=False,

    kernel_initializer="he_normal",

    kernel_regularizer=regularizers.l2(L2)

)(x)

x = layers.BatchNormalization()(x)

x = layers.ReLU()(x)

x = layers.Dropout(0.35)(x)

salida = layers.Dense(

    N_CLASSES,

    activation="softmax",

    name="clasificacion"

)(x)

model = tf.keras.Model(

    entrada,

    salida,

    name="CaminoSeguro_Residual_V12"

)


# ==========================================
# 11. OPTIMIZADOR
# ==========================================

optimizer = tf.keras.optimizers.AdamW(

    learning_rate=LEARNING_RATE,

    weight_decay=WEIGHT_DECAY,

    clipnorm=1.0

)

model.compile(

    optimizer=optimizer,

    loss=tf.keras.losses.CategoricalCrossentropy(),

    metrics=[

        tf.keras.metrics.CategoricalAccuracy(
            name="accuracy"
        )

    ]

)

model.summary()

print(
    "\nPARAMETROS:",
    model.count_params()
)


with open(

    MODELS / "classes.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        CLASSES,

        f,

        indent=4

    )


# ==========================================
# 12. OBTENER PREDICCIONES
# ==========================================

def predecir(modelo, dataset):

    verdaderas = []

    probabilidades = []

    for imagenes, etiquetas in dataset:

        p = modelo(

            imagenes,

            training=False

        ).numpy()

        probabilidades.append(p)

        verdaderas.extend(

            np.argmax(

                etiquetas.numpy(),

                axis=1

            ).tolist()

        )

    return (

        np.array(verdaderas),

        np.concatenate(
            probabilidades,
            axis=0
        )

    )


def calcular_metricas(y_true, probabilidades):

    pred = np.argmax(

        probabilidades,

        axis=1

    )

    return {

        "accuracy": float(

            accuracy_score(
                y_true,
                pred
            )

        ),

        "balanced_accuracy": float(

            balanced_accuracy_score(
                y_true,
                pred
            )

        ),

        "macro_f1": float(

            f1_score(

                y_true,

                pred,

                labels=np.arange(N_CLASSES),

                average="macro",

                zero_division=0

            )

        )

    }


# ==========================================
# 13. DOBLE VALIDACION
# ==========================================

class EvaluacionCallback(
    tf.keras.callbacks.Callback
):

    def on_epoch_end(self, epoch, logs=None):

        logs = logs if logs is not None else {}

        y1, p1 = predecir(

            self.model,

            val_ds

        )

        y2, p2 = predecir(

            self.model,

            val_nueva_ds

        )

        m1 = calcular_metricas(y1, p1)

        m2 = calcular_metricas(y2, p2)

        b1 = m1["balanced_accuracy"]

        b2 = m2["balanced_accuracy"]

        combinada = 0.7 * b1 + 0.3 * b2

        logs["val_balanced_accuracy"] = b1

        logs["val_nueva_balanced_accuracy"] = b2

        logs["val_combined_balanced_accuracy"] = (
            combinada
        )

        logs["val_nueva_accuracy"] = (
            m2["accuracy"]
        )

        print("\n")

        print(

            f"Balanced ORIGINAL: "
            f"{b1 * 100:.2f}%"

        )

        print(

            f"Balanced NUEVA: "
            f"{b2 * 100:.2f}%"

        )

        print(

            f"Balanced COMBINADA: "
            f"{combinada * 100:.2f}%"

        )


# ==========================================
# 14. CALLBACKS
# ==========================================

callbacks = [

    EvaluacionCallback(),

    tf.keras.callbacks.ModelCheckpoint(

        str(MODELS / "best_model.keras"),

        monitor="val_combined_balanced_accuracy",

        mode="max",

        save_best_only=True,

        verbose=1

    ),

    tf.keras.callbacks.ModelCheckpoint(

        str(MODELS / "best_original.keras"),

        monitor="val_balanced_accuracy",

        mode="max",

        save_best_only=True,

        verbose=1

    ),

    tf.keras.callbacks.EarlyStopping(

        monitor="val_combined_balanced_accuracy",

        mode="max",

        patience=25,

        restore_best_weights=True,

        verbose=1

    ),

    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_combined_balanced_accuracy",

        mode="max",

        factor=0.5,

        patience=8,

        min_lr=0.000005,

        verbose=1

    ),

    tf.keras.callbacks.CSVLogger(

        str(RESULTS / "historial.csv")

    ),

    tf.keras.callbacks.TerminateOnNaN()

]


# ==========================================
# 15. ENTRENAMIENTO
# ==========================================

print("\n" + "=" * 65)

print("EXPERIMENTO 12 - CNN RESIDUAL")

print("Muestreo equilibrado")

print("Batch Normalization")

print("MixUp")

print("AdamW")

print("Regularizacion L2")

print("=" * 65 + "\n")


history = model.fit(

    train_ds,

    steps_per_epoch=STEPS_PER_EPOCH,

    validation_data=val_ds,

    epochs=EPOCHS,

    callbacks=callbacks

)


# ==========================================
# 16. CARGAR MEJOR MODELO
# ==========================================

model = tf.keras.models.load_model(

    MODELS / "best_model.keras",

    compile=False

)

model.save(

    MODELS / "camino_seguro.keras"

)

model.save(

    MODELS / "camino_seguro.h5"

)


# ==========================================
# 17. EVALUACION FINAL
# ==========================================

def evaluar(modelo, dataset, nombre):

    y_true, probabilidades = predecir(

        modelo,

        dataset

    )

    y_pred = np.argmax(

        probabilidades,

        axis=1

    )

    metricas = calcular_metricas(

        y_true,

        probabilidades

    )

    print("\n" + "=" * 65)

    print(
        f"RESULTADOS - {nombre.upper()}"
    )

    print("=" * 65)

    print(

        f"Accuracy: "
        f"{metricas['accuracy'] * 100:.2f}%"

    )

    print(

        f"Balanced Accuracy: "
        f"{metricas['balanced_accuracy'] * 100:.2f}%"

    )

    print(

        f"Macro F1: "
        f"{metricas['macro_f1'] * 100:.2f}%"

    )

    reporte = classification_report(

        y_true,

        y_pred,

        labels=np.arange(N_CLASSES),

        target_names=CLASSES,

        digits=4,

        zero_division=0

    )

    print("\n" + reporte)

    with open(

        RESULTS / f"reporte_{nombre}.txt",

        "w",

        encoding="utf-8"

    ) as f:

        f.write(reporte)

    fig, ax = plt.subplots(
        figsize=(9, 8)
    )

    ConfusionMatrixDisplay.from_predictions(

        y_true,

        y_pred,

        labels=np.arange(N_CLASSES),

        display_labels=CLASSES,

        xticks_rotation=45,

        cmap="Greens",

        ax=ax

    )

    plt.title(nombre)

    plt.tight_layout()

    plt.savefig(

        RESULTS / f"confusion_{nombre}.png",

        dpi=150

    )

    plt.close()

    metricas["recall_por_clase"] = {

        clase: (

            float(

                np.mean(
                    y_pred[y_true == i] == i
                )

            )

            if np.any(y_true == i)

            else None

        )

        for i, clase in enumerate(CLASSES)

    }

    return metricas


# Evaluacion real del entrenamiento,
# sin MixUp ni Data Augmentation.

resultado_train = evaluar(

    model,

    train_eval_ds,

    "entrenamiento_limpio"

)

resultado_original = evaluar(

    model,

    val_ds,

    "validacion_original"

)

resultado_nuevo = evaluar(

    model,

    val_nueva_ds,

    "validacion_nueva"

)


# ==========================================
# 18. MODELO ALTERNATIVO
# ==========================================

alternativo = tf.keras.models.load_model(

    MODELS / "best_original.keras",

    compile=False

)

alternativo_original = evaluar(

    alternativo,

    val_ds,

    "alternativo_original"

)

alternativo_nuevo = evaluar(

    alternativo,

    val_nueva_ds,

    "alternativo_nueva"

)


# ==========================================
# 19. GRAFICAS
# ==========================================

hist = history.history

epocas = np.arange(

    1,

    len(hist["loss"]) + 1

)

mejor_epoca = int(

    np.argmax(

        hist["val_combined_balanced_accuracy"]

    ) + 1

)

plt.figure(figsize=(12, 7))

plt.plot(

    epocas,

    hist["val_balanced_accuracy"],

    label="Balanced original"

)

plt.plot(

    epocas,

    hist["val_nueva_balanced_accuracy"],

    label="Balanced nueva"

)

plt.plot(

    epocas,

    hist["val_combined_balanced_accuracy"],

    label="Balanced combinada"

)

plt.axhline(

    y=0.70,

    linestyle="--",

    label="Meta 70%"

)

plt.axhline(

    y=0.5496,

    linestyle=":",

    label="Ensemble anterior 54.96%"

)

plt.axvline(

    x=mejor_epoca,

    linestyle=":",

    label="Mejor epoca"

)

plt.xlabel("Epoca")

plt.ylabel("Balanced Accuracy")

plt.title("CaminoSeguro - Experimento 12")

plt.ylim(0, 1.05)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS / "accuracy.png",

    dpi=150

)

plt.close()


plt.figure(figsize=(10, 6))

plt.plot(

    epocas,

    hist["loss"],

    label="Entrenamiento con MixUp"

)

plt.plot(

    epocas,

    hist["val_loss"],

    label="Validacion"

)

plt.xlabel("Epoca")

plt.ylabel("Loss")

plt.title("Funcion de costo")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS / "loss.png",

    dpi=150

)

plt.close()


# ==========================================
# 20. GUARDAR CONFIGURACION
# ==========================================

preprocesamiento = {

    "img_size": IMG_SIZE,

    "channels": 3,

    "normalizacion": "0_a_1",

    "resize": "resize_with_pad",

    "mantener_proporciones": True,

    "relleno": 0,

    "classes": CLASSES

}

with open(

    MODELS / "preprocessing.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        preprocesamiento,

        f,

        indent=4

    )


# ==========================================
# 21. GUARDAR RESUMEN
# ==========================================

combinada = (

    0.7 * resultado_original["balanced_accuracy"]

    +

    0.3 * resultado_nuevo["balanced_accuracy"]

)

resumen = {

    "experimento": 12,

    "arquitectura": "CNN residual propia",

    "transfer_learning": False,

    "parametros": int(model.count_params()),

    "dataset": "dataset_experimento_11",

    "imagenes_train": int(len(rutas_train)),

    "imagenes_val_original": int(len(rutas_val)),

    "imagenes_val_nueva": int(len(rutas_nueva)),

    "mixup": True,

    "muestreo_equilibrado": True,

    "optimizer": "AdamW",

    "mejor_epoca": mejor_epoca,

    "epocas_ejecutadas": len(hist["loss"]),

    "train_limpio": resultado_train,

    "validacion_original": resultado_original,

    "validacion_nueva": resultado_nuevo,

    "balanced_combinada": float(combinada),

    "alternativo_original": alternativo_original,

    "alternativo_nuevo": alternativo_nuevo

}

with open(

    RESULTS / "resumen.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(

        resumen,

        f,

        indent=4

    )


# ==========================================
# 22. COMPARACION FINAL
# ==========================================

print("\n" + "=" * 75)

print("COMPARACION FINAL")

print("=" * 75)

print(

    f"{'Modelo':25s}"

    f"{'Val original':>20s}"

    f"{'Val nueva':>20s}"

)

print("-" * 75)

anteriores = [

    ("Experimento 6", 52.52, 32.41),

    ("Experimento 9", 51.35, 39.20),

    ("Experimento 10", 54.96, 34.27),

    ("Experimento 11", 46.19, 46.39)

]

for nombre, b1, b2 in anteriores:

    print(

        f"{nombre:25s}"

        f"{b1:19.2f}%"

        f"{b2:19.2f}%"

    )

print(

    f"{'Experimento 12':25s}"

    f"{resultado_original['balanced_accuracy'] * 100:19.2f}%"

    f"{resultado_nuevo['balanced_accuracy'] * 100:19.2f}%"

)

print(

    f"{'Exp. 12 alternativo':25s}"

    f"{alternativo_original['balanced_accuracy'] * 100:19.2f}%"

    f"{alternativo_nuevo['balanced_accuracy'] * 100:19.2f}%"

)

print("-" * 75)

print(

    f"\nBalanced combinada: "
    f"{combinada * 100:.2f}%"

)

print(

    f"Mejor epoca: {mejor_epoca}"

)

print(

    f"Parametros totales: "
    f"{model.count_params():,}"

)

print("\nModelo guardado en:")

print(MODELS)

print("\nResultados guardados en:")

print(RESULTS)

print("\nENTRENAMIENTO FINALIZADO")