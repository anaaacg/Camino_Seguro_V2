import os
import gc
import re
import json
import csv
import itertools
import random

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import tensorflow as tf

from pathlib import Path

from sklearn.model_selection import (
    StratifiedGroupKFold
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    f1_score
)

from tensorflow.keras import layers
from tensorflow.keras import regularizers


# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "dataset_experimento_11"

MODELS = ROOT / "models" / "experimento_13"

RESULTS = ROOT / "results" / "experimento_13"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42

N_TRIALS = 12

EPOCHS_SEARCH = 15

TOP_K = 3

N_FOLDS = 3

EPOCHS_CV = 25

EPOCHS_FINAL = 70

CLASSES = [
    "calle",
    "desnivel",
    "escalera_baja",
    "escalera_sube",
    "libre",
    "obstaculo"
]

N_CLASSES = len(CLASSES)

AUTOTUNE = tf.data.AUTOTUNE

random.seed(SEED)

np.random.seed(SEED)

tf.keras.utils.set_random_seed(SEED)


# ==========================================
# 2. ESPACIO DE HIPERPARAMETROS
# ==========================================

SPACE = {

    "architecture": [
        "cnn",
        "residual",
        "separable"
    ],

    "img_size": [
        128,
        160
    ],

    "roi": [
        False,
        True
    ],

    "activation": [
        "relu",
        "swish",
        "leaky_relu"
    ],

    "optimizer": [
        "adam",
        "adamw"
    ],

    "lr": [
        0.001,
        0.0005,
        0.0003
    ],

    "dropout": [
        0.20,
        0.35,
        0.45
    ],

    "l2": [
        0.00001,
        0.0001
    ],

    "loss": [
        "crossentropy",
        "focal"
    ],

    "erasing": [
        False,
        True
    ],

    "balance": [
        "moderado",
        "completo"
    ],

    "batch_size": [
        16,
        24,
        32
    ]

}


# ==========================================
# 3. IDENTIFICAR GRUPOS
# ==========================================

def obtener_grupo(ruta, clase):

    nombre = ruta.stem.lower()

    # Fotografias originales consecutivas.
    # Bloques aproximados de 25 capturas.

    original = re.fullmatch(
        r"original_(.+)_(\d+)",
        nombre
    )

    if original:

        origen = original.group(1)

        numero = int(original.group(2))

        bloque = numero // 25

        return (
            f"original_{origen}_{bloque}"
        )

    # Fotografias nuevas.
    # Agrupacion aproximada por numeracion.

    nueva = re.fullmatch(
        r"nueva_(\d+)",
        nombre
    )

    if nueva:

        numero = int(nueva.group(1))

        bloque = numero // 15

        return f"nueva_{bloque}"

    # Fotografias numeradas.

    if nombre.isdigit():

        numero = int(nombre)

        return (
            f"{clase}_{numero // 25}"
        )

    # Imagenes externas sin informacion
    # de la sesion de captura.

    return f"individual_{clase}_{nombre}"


# ==========================================
# 4. RECOPILAR DATASET
# ==========================================

def recopilar(carpeta):

    rutas = []
    etiquetas = []
    grupos = []

    for i, clase in enumerate(CLASSES):

        directorio = (
            DATASET / carpeta / clase
        )

        archivos = sorted([

            p for p in directorio.rglob("*")

            if p.is_file()

            and p.suffix.lower() in [
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp"
            ]

        ])

        for ruta in archivos:

            rutas.append(str(ruta))

            etiquetas.append(i)

            grupos.append(
                obtener_grupo(ruta, clase)
            )

    return (

        np.array(rutas),

        np.array(
            etiquetas,
            dtype=np.int32
        ),

        np.array(grupos)

    )


X, Y, GROUPS = recopilar("train")

X_ORIG, Y_ORIG, _ = recopilar(
    "validation"
)

X_NEW, Y_NEW, _ = recopilar(
    "validation_nueva"
)

assert len(X) == 1704
assert len(X_ORIG) == 571
assert len(X_NEW) == 113


print("\nDATASET VERIFICADO")

print("Train:", len(X))

print("Validacion original:", len(X_ORIG))

print("Validacion nueva:", len(X_NEW))

print("Grupos aproximados:", len(np.unique(GROUPS)))


# ==========================================
# 5. CREAR FOLDS
# ==========================================

splitter = StratifiedGroupKFold(

    n_splits=N_FOLDS,

    shuffle=True,

    random_state=SEED

)

FOLDS = list(

    splitter.split(
        X,
        Y,
        GROUPS
    )

)

print("\nDISTRIBUCION DE FOLDS")

for i, (train_idx, val_idx) in enumerate(FOLDS):

    grupos_train = set(
        GROUPS[train_idx]
    )

    grupos_val = set(
        GROUPS[val_idx]
    )

    assert not (
        grupos_train & grupos_val
    ), "Grupos compartidos!"

    assert len(np.unique(Y[train_idx])) == N_CLASSES

    assert len(np.unique(Y[val_idx])) == N_CLASSES

    print(
        f"\nFold {i + 1}: "
        f"Train={len(train_idx)} "
        f"Val={len(val_idx)}"
    )

    for j, clase in enumerate(CLASSES):

        print(

            f"{clase:20s} "

            f"Train={np.sum(Y[train_idx] == j):4d} "

            f"Val={np.sum(Y[val_idx] == j):4d}"

        )


with open(

    RESULTS / "grupos.csv",

    "w",

    newline="",

    encoding="utf-8-sig"

) as f:

    writer = csv.writer(f)

    writer.writerow([
        "archivo",
        "clase",
        "grupo",
        "fold_validacion"
    ])

    for fold, (_, val_idx) in enumerate(FOLDS):

        for i in val_idx:

            writer.writerow([
                str(Path(X[i]).relative_to(DATASET)),
                CLASSES[Y[i]],
                GROUPS[i],
                fold + 1
            ])


# ==========================================
# 6. PREPROCESAMIENTO
# ==========================================

def crear_loader(config):

    size = config["img_size"]

    roi = config["roi"]

    def cargar(ruta, etiqueta):

        imagen = tf.io.decode_image(

            tf.io.read_file(ruta),

            channels=3,

            expand_animations=False

        )

        imagen.set_shape([
            None, None, 3
        ])

        imagen = tf.image.convert_image_dtype(

            imagen,

            tf.float32

        )

        if roi:

            # Conservar 80% inferior.
            # No eliminar los laterales.

            alto = tf.shape(imagen)[0]

            inicio = tf.cast(

                tf.cast(alto, tf.float32)
                * 0.20,

                tf.int32

            )

            imagen = imagen[inicio:, :, :]

        imagen = tf.image.resize_with_pad(

            imagen,

            size,

            size,

            antialias=True

        )

        imagen = tf.clip_by_value(
            imagen, 0.0, 1.0
        )

        imagen.set_shape([
            size, size, 3
        ])

        etiqueta = tf.one_hot(

            etiqueta,

            N_CLASSES

        )

        return imagen, etiqueta

    return cargar


# ==========================================
# 7. DATA AUGMENTATION
# ==========================================

def crear_augmentation():

    return tf.keras.Sequential([

        layers.RandomFlip(
            "horizontal"
        ),

        layers.RandomRotation(
            0.02,
            fill_mode="reflect"
        ),

        layers.RandomTranslation(
            0.03,
            0.04,
            fill_mode="reflect"
        ),

        layers.RandomZoom(
            (-0.07, 0.07),
            fill_mode="reflect"
        ),

        layers.RandomContrast(
            0.15
        ),

        layers.RandomBrightness(
            0.10,
            value_range=(0.0, 1.0)
        )

    ])


# ==========================================
# 8. RANDOM ERASING
# ==========================================

def random_erasing(imagen):

    alto = tf.shape(imagen)[0]

    ancho = tf.shape(imagen)[1]

    def borrar():

        h = tf.cast(

            tf.cast(alto, tf.float32)

            * tf.random.uniform(
                [], 0.08, 0.20
            ),

            tf.int32

        )

        w = tf.cast(

            tf.cast(ancho, tf.float32)

            * tf.random.uniform(
                [], 0.08, 0.20
            ),

            tf.int32

        )

        h = tf.maximum(h, 1)

        w = tf.maximum(w, 1)

        y = tf.random.uniform(

            [],

            0,

            alto - h + 1,

            dtype=tf.int32

        )

        x = tf.random.uniform(

            [],

            0,

            ancho - w + 1,

            dtype=tf.int32

        )

        mascara = tf.zeros(
            [h, w, 1]
        )

        paddings = [

            [y, alto - y - h],

            [x, ancho - x - w],

            [0, 0]

        ]

        mascara = tf.pad(

            mascara,

            paddings,

            constant_values=1

        )

        media = tf.reduce_mean(

            imagen,

            axis=[0, 1],

            keepdims=True

        )

        return (

            imagen * mascara

            + media * (1 - mascara)

        )

    return tf.cond(

        tf.random.uniform([]) < 0.25,

        borrar,

        lambda: imagen

    )


# ==========================================
# 9. CONSTRUIR DATASETS
# ==========================================

def crear_dataset(

    rutas,

    etiquetas,

    config,

    training=False

):

    loader = crear_loader(config)

    ds = tf.data.Dataset.from_tensor_slices(

        (rutas, etiquetas)

    )

    ds = ds.map(

        loader,

        num_parallel_calls=AUTOTUNE

    )

    ds = ds.cache()

    if training:

        conteos = np.bincount(

            etiquetas,

            minlength=N_CLASSES

        )

        pesos = len(etiquetas) / (

            N_CLASSES * conteos

        )

        if config["balance"] == "moderado":

            pesos = np.sqrt(pesos)

        pesos = pesos / np.mean(pesos)

        pesos = tf.constant(

            pesos,

            dtype=tf.float32

        )

        augmentation = crear_augmentation()

        ds = ds.shuffle(

            len(rutas),

            seed=SEED,

            reshuffle_each_iteration=True

        )

        ds = ds.batch(
            config["batch_size"]
        )

        def preparar(x, y):

            x = augmentation(

                x,

                training=True

            )

            x = tf.clip_by_value(
                x, 0.0, 1.0
            )

            if config["erasing"]:

                x = tf.map_fn(

                    random_erasing,

                    x,

                    fn_output_signature=tf.float32

                )

            indices = tf.argmax(

                y,

                axis=1

            )

            sample_weights = tf.gather(

                pesos,

                indices

            )

            return x, y, sample_weights

        ds = ds.map(

            preparar,

            num_parallel_calls=AUTOTUNE

        )

    else:

        ds = ds.batch(
            config["batch_size"]
        )

    return ds.prefetch(AUTOTUNE)


# ==========================================
# 10. FUNCIONES DE ACTIVACION
# ==========================================

def activar(x, config):

    nombre = config["activation"]

    if nombre == "leaky_relu":

        return layers.LeakyReLU(
            alpha=0.1
        )(x)

    return layers.Activation(
        nombre
    )(x)


# ==========================================
# 11. BLOQUE CONVOLUCIONAL
# ==========================================

def conv_bn(

    x,

    filters,

    config,

    kernel=3,

    stride=1,

    activar_salida=True,

    separable=False

):

    reg = regularizers.l2(
        config["l2"]
    )

    if separable:

        x = layers.SeparableConv2D(

            filters,

            kernel,

            strides=stride,

            padding="same",

            use_bias=False,

            depthwise_initializer="he_normal",

            pointwise_initializer="he_normal",

            depthwise_regularizer=reg,

            pointwise_regularizer=reg

        )(x)

    else:

        x = layers.Conv2D(

            filters,

            kernel,

            strides=stride,

            padding="same",

            use_bias=False,

            kernel_initializer="he_normal",

            kernel_regularizer=reg

        )(x)

    x = layers.BatchNormalization()(x)

    if activar_salida:

        x = activar(x, config)

    return x


# ==========================================
# 12. BLOQUE RESIDUAL
# ==========================================

def residual(x, filters, config, stride=1):

    shortcut = x

    x = conv_bn(

        x,

        filters,

        config,

        stride=stride

    )

    x = conv_bn(

        x,

        filters,

        config,

        activar_salida=False

    )

    if (

        stride != 1

        or shortcut.shape[-1] != filters

    ):

        shortcut = conv_bn(

            shortcut,

            filters,

            config,

            kernel=1,

            stride=stride,

            activar_salida=False

        )

    x = layers.Add()([
        x, shortcut
    ])

    return activar(x, config)


# ==========================================
# 13. FOCAL LOSS
# ==========================================

@tf.keras.utils.register_keras_serializable(
    package="CaminoSeguro"
)
def focal_loss(y_true, y_pred):

    y_pred = tf.clip_by_value(

        y_pred,

        1e-7,

        1.0 - 1e-7

    )

    gamma = 2.0

    perdida = (

        -y_true

        * tf.pow(
            1.0 - y_pred,
            gamma
        )

        * tf.math.log(y_pred)

    )

    return tf.reduce_sum(

        perdida,

        axis=-1

    )


# ==========================================
# 14. CONSTRUIR MODELO DESDE CERO
# ==========================================

def construir_modelo(config):

    size = config["img_size"]

    entrada = layers.Input(
        shape=(size, size, 3)
    )

    arquitectura = config["architecture"]

    x = conv_bn(

        entrada,

        16,

        config,

        kernel=5,

        stride=2

    )

    if arquitectura == "residual":

        x = layers.MaxPooling2D(2)(x)

        x = residual(
            x, 16, config
        )

        x = residual(
            x, 32, config, stride=2
        )

        x = residual(
            x, 64, config, stride=2
        )

        x = residual(
            x, 96, config
        )

    else:

        separable = (
            arquitectura == "separable"
        )

        for filters in [24, 48, 96]:

            x = conv_bn(

                x,

                filters,

                config,

                separable=separable

            )

            x = layers.MaxPooling2D(2)(x)

    x = layers.SpatialDropout2D(
        0.10
    )(x)

    # Reducir dimensionalidad conservando
    # una distribucion espacial de 2x2.

    h = int(x.shape[1])

    w = int(x.shape[2])

    x = layers.AveragePooling2D(

        pool_size=(h // 2, w // 2),

        strides=(h // 2, w // 2)

    )(x)

    x = layers.Flatten()(x)

    x = layers.Dense(

        64,

        use_bias=False,

        kernel_initializer="he_normal",

        kernel_regularizer=regularizers.l2(
            config["l2"]
        )

    )(x)

    x = layers.BatchNormalization()(x)

    x = activar(x, config)

    x = layers.Dropout(
        config["dropout"]
    )(x)

    salida = layers.Dense(

        N_CLASSES,

        activation="softmax"

    )(x)

    modelo = tf.keras.Model(

        entrada,

        salida

    )

    if config["optimizer"] == "adamw":

        optimizer = tf.keras.optimizers.AdamW(

            learning_rate=config["lr"],

            weight_decay=0.0001,

            clipnorm=1.0

        )

    else:

        optimizer = tf.keras.optimizers.Adam(

            learning_rate=config["lr"],

            clipnorm=1.0

        )

    loss = (

        focal_loss

        if config["loss"] == "focal"

        else "categorical_crossentropy"

    )

    modelo.compile(

        optimizer=optimizer,

        loss=loss,

        metrics=["accuracy"]

    )

    return modelo


# ==========================================
# 15. EVALUAR
# ==========================================

def evaluar(modelo, dataset):

    verdaderas = []

    predichas = []

    for x, y in dataset:

        p = modelo(

            x,

            training=False

        ).numpy()

        verdaderas.extend(

            np.argmax(y.numpy(), axis=1)

        )

        predichas.extend(

            np.argmax(p, axis=1)

        )

    verdaderas = np.array(verdaderas)

    predichas = np.array(predichas)

    return {

        "accuracy": float(

            accuracy_score(
                verdaderas,
                predichas
            )

        ),

        "balanced": float(

            balanced_accuracy_score(
                verdaderas,
                predichas
            )

        ),

        "macro_f1": float(

            f1_score(

                verdaderas,

                predichas,

                average="macro",

                zero_division=0

            )

        ),

        "y_true": verdaderas,

        "y_pred": predichas

    }


# ==========================================
# 16. CALLBACK BALANCED ACCURACY
# ==========================================

class BalancedCallback(
    tf.keras.callbacks.Callback
):

    def __init__(self, dataset):

        super().__init__()

        self.dataset = dataset

    def on_epoch_end(self, epoch, logs=None):

        resultado = evaluar(

            self.model,

            self.dataset

        )

        logs["val_balanced"] = (

            resultado["balanced"]

        )

        print(

            f"\nBalanced Accuracy: "

            f"{resultado['balanced'] * 100:.2f}%"

        )


# ==========================================
# 17. ENTRENAR UNA CONFIGURACION
# ==========================================

def entrenar_fold(

    config,

    train_idx,

    val_idx,

    epochs,

    nombre,

    paciencia

):

    tf.keras.backend.clear_session()

    gc.collect()

    tf.keras.utils.set_random_seed(SEED)

    print("\n" + "=" * 65)

    print(nombre)

    print(json.dumps(config, indent=2))

    print("=" * 65)

    train_ds = crear_dataset(

        X[train_idx],

        Y[train_idx],

        config,

        training=True

    )

    val_ds = crear_dataset(

        X[val_idx],

        Y[val_idx],

        config

    )

    modelo = construir_modelo(config)

    parametros = modelo.count_params()

    callbacks = [

        BalancedCallback(val_ds),

        tf.keras.callbacks.EarlyStopping(

            monitor="val_balanced",

            mode="max",

            patience=paciencia,

            restore_best_weights=True

        ),

        tf.keras.callbacks.ReduceLROnPlateau(

            monitor="val_balanced",

            mode="max",

            patience=4,

            factor=0.5,

            min_lr=0.00001

        ),

        tf.keras.callbacks.TerminateOnNaN()

    ]

    history = modelo.fit(

        train_ds,

        validation_data=val_ds,

        epochs=epochs,

        callbacks=callbacks,

        verbose=2

    )

    resultado = evaluar(

        modelo,

        val_ds

    )

    mejor_epoca = int(

        np.argmax(

            history.history["val_balanced"]

        ) + 1

    )

    salida = {

        "balanced": resultado["balanced"],

        "accuracy": resultado["accuracy"],

        "macro_f1": resultado["macro_f1"],

        "parametros": int(parametros),

        "mejor_epoca": mejor_epoca

    }

    print("\nRESULTADO:", salida)

    del modelo, train_ds, val_ds

    tf.keras.backend.clear_session()

    gc.collect()

    return salida


# ==========================================
# 18. GENERAR CONFIGURACIONES
# ==========================================

def generar_configuraciones():

    rng = random.Random(SEED)

    configuraciones = []

    # Configuracion de referencia.
    # No depende de pesos anteriores.

    baseline = {

        "architecture": "cnn",

        "img_size": 128,

        "roi": False,

        "activation": "relu",

        "optimizer": "adam",

        "lr": 0.001,

        "dropout": 0.20,

        "l2": 0.00001,

        "loss": "crossentropy",

        "erasing": False,

        "balance": "moderado",

        "batch_size": 16

    }

    configuraciones.append(baseline)

    while len(configuraciones) < N_TRIALS:

        config = {

            clave: rng.choice(valores)

            for clave, valores in SPACE.items()

        }

        if config not in configuraciones:

            configuraciones.append(config)

    return configuraciones


# ==========================================
# 19. GUARDAR JSON
# ==========================================

def guardar_json(nombre, datos):

    destino = RESULTS / nombre

    temporal = destino.with_suffix(".tmp")

    temporal.write_text(

        json.dumps(

            datos,

            indent=4,

            ensure_ascii=False

        ),

        encoding="utf-8"

    )

    temporal.replace(destino)


# ==========================================
# 20. FASE 1 - RANDOM SEARCH
# ==========================================

CONFIGS = generar_configuraciones()

ranking = []

print("\n" + "=" * 65)

print("FASE 1 - RANDOM SEARCH")

print("=" * 65)

train_idx, val_idx = FOLDS[0]

for i, config in enumerate(CONFIGS):

    resultado = entrenar_fold(

        config,

        train_idx,

        val_idx,

        EPOCHS_SEARCH,

        nombre=f"TRIAL {i + 1}/{N_TRIALS}",

        paciencia=6

    )

    ranking.append({

        "trial": i + 1,

        "config": config,

        **resultado

    })

    guardar_json(

        "random_search.json",

        ranking

    )

ranking.sort(

    key=lambda r: r["balanced"],

    reverse=True

)

print("\nRANKING RANDOM SEARCH\n")

for r in ranking:

    print(

        f"Trial {r['trial']:02d} | "

        f"Balanced={r['balanced'] * 100:.2f}% | "

        f"{r['config']['architecture']} | "

        f"ROI={r['config']['roi']} | "

        f"{r['config']['loss']}"

    )


# ==========================================
# 21. FASE 2 - CROSS VALIDATION
# ==========================================

print("\n" + "=" * 65)

print("FASE 2 - CROSS VALIDATION")

print("=" * 65)

candidatos = ranking[:TOP_K]

resultados_cv = []

for candidato in candidatos:

    config = candidato["config"]

    scores = []

    folds_resultados = []

    for fold, (train_idx, val_idx) in enumerate(FOLDS):

        resultado = entrenar_fold(

            config,

            train_idx,

            val_idx,

            EPOCHS_CV,

            nombre=(

                f"TRIAL {candidato['trial']} "

                f"| FOLD {fold + 1}/{N_FOLDS}"

            ),

            paciencia=8

        )

        scores.append(

            resultado["balanced"]

        )

        folds_resultados.append(resultado)

    media = float(

        np.mean(scores)

    )

    desviacion = float(

        np.std(scores, ddof=1)

    )

    resultados_cv.append({

        "trial": candidato["trial"],

        "config": config,

        "folds": folds_resultados,

        "mean": media,

        "std": desviacion,

        "scores": scores

    })

    guardar_json(

        "cross_validation.json",

        resultados_cv

    )

    print(

        f"\nTrial {candidato['trial']} "

        f"CV: {media * 100:.2f}% "

        f"+/- {desviacion * 100:.2f}%"

    )


resultados_cv.sort(

    key=lambda r: r["mean"],

    reverse=True

)


# ==========================================
# 22. CONFIGURACION GANADORA
# ==========================================

ganador = resultados_cv[0]

config = ganador["config"]

print("\n" + "=" * 65)

print("CONFIGURACION GANADORA")

print("=" * 65)

print(

    json.dumps(

        ganador,

        indent=4

    )

)

guardar_json(

    "mejor_configuracion.json",

    ganador

)


# ==========================================
# 23. FASE 3 - ENTRENAMIENTO DEFINITIVO
# ==========================================

print("\n" + "=" * 65)

print("FASE 3 - ENTRENAMIENTO DEFINITIVO")

print("=" * 65)

tf.keras.backend.clear_session()

gc.collect()

tf.keras.utils.set_random_seed(SEED)

train_ds = crear_dataset(

    X,

    Y,

    config,

    training=True

)

val_original = crear_dataset(

    X_ORIG,

    Y_ORIG,

    config

)

val_nueva = crear_dataset(

    X_NEW,

    Y_NEW,

    config

)

modelo = construir_modelo(config)

modelo.summary()


# ==========================================
# 24. DOBLE VALIDACION
# ==========================================

class DobleValidacion(
    tf.keras.callbacks.Callback
):

    def on_epoch_end(self, epoch, logs=None):

        original = evaluar(

            self.model,

            val_original

        )

        nueva = evaluar(

            self.model,

            val_nueva

        )

        b1 = original["balanced"]

        b2 = nueva["balanced"]

        combinada = (

            0.7 * b1 + 0.3 * b2

        )

        logs["val_balanced"] = b1

        logs["val_new_balanced"] = b2

        logs["val_combined"] = combinada

        print(

            f"\nBalanced original: "

            f"{b1 * 100:.2f}%"

        )

        print(

            f"Balanced nueva: "

            f"{b2 * 100:.2f}%"

        )

        print(

            f"Balanced combinada: "

            f"{combinada * 100:.2f}%"

        )


callbacks = [

    DobleValidacion(),

    tf.keras.callbacks.ModelCheckpoint(

        str(MODELS / "best_model.keras"),

        monitor="val_combined",

        mode="max",

        save_best_only=True,

        verbose=1

    ),

    tf.keras.callbacks.ModelCheckpoint(

        str(MODELS / "best_original.keras"),

        monitor="val_balanced",

        mode="max",

        save_best_only=True,

        verbose=1

    ),

    tf.keras.callbacks.EarlyStopping(

        monitor="val_combined",

        mode="max",

        patience=15,

        restore_best_weights=True,

        verbose=1

    ),

    tf.keras.callbacks.ReduceLROnPlateau(

        monitor="val_combined",

        mode="max",

        patience=6,

        factor=0.5,

        min_lr=0.00001,

        verbose=1

    ),

    tf.keras.callbacks.CSVLogger(

        str(RESULTS / "historial_final.csv")

    ),

    tf.keras.callbacks.TerminateOnNaN()

]

modelo.fit(

    train_ds,

    validation_data=val_original,

    epochs=EPOCHS_FINAL,

    callbacks=callbacks

)


# ==========================================
# 25. EVALUACION FINAL
# ==========================================

modelo = tf.keras.models.load_model(

    MODELS / "best_model.keras",

    compile=False

)

original = evaluar(

    modelo,

    val_original

)

nueva = evaluar(

    modelo,

    val_nueva

)

for nombre, resultado in [

    ("original", original),

    ("nueva", nueva)

]:

    print("\n" + "=" * 65)

    print(
        "VALIDACION", nombre.upper()
    )

    print("=" * 65)

    print(

        f"Accuracy: "

        f"{resultado['accuracy'] * 100:.2f}%"

    )

    print(

        f"Balanced Accuracy: "

        f"{resultado['balanced'] * 100:.2f}%"

    )

    reporte = classification_report(

        resultado["y_true"],

        resultado["y_pred"],

        labels=np.arange(N_CLASSES),

        target_names=CLASSES,

        digits=4,

        zero_division=0

    )

    print(reporte)

    (RESULTS / f"reporte_{nombre}.txt").write_text(

        reporte,

        encoding="utf-8"

    )


# ==========================================
# 26. GUARDAR MODELO
# ==========================================

modelo.save(

    MODELS / "camino_seguro.h5"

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


with open(

    MODELS / "preprocessing.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump({

        "img_size": config["img_size"],

        "roi": config["roi"],

        "roi_top_removed": (

            0.20 if config["roi"] else 0

        ),

        "normalizacion": "0_a_1",

        "resize": "resize_with_pad",

        "classes": CLASSES

    }, f, indent=4)


# ==========================================
# 27. RESUMEN FINAL
# ==========================================

resumen = {

    "experimento": 13,

    "configuracion": config,

    "cross_validation_mean": ganador["mean"],

    "cross_validation_std": ganador["std"],

    "parametros": int(modelo.count_params()),

    "transfer_learning": False,

    "balanced_original": original["balanced"],

    "balanced_nueva": nueva["balanced"],

    "balanced_combinada": (

        0.7 * original["balanced"]

        + 0.3 * nueva["balanced"]

    ),

    "accuracy_original": original["accuracy"],

    "accuracy_nueva": nueva["accuracy"]

}

guardar_json(

    "resumen.json",

    resumen

)


print("\n" + "=" * 65)

print("RESULTADOS FINALES")

print("=" * 65)

print(

    json.dumps(

        resumen,

        indent=4

    )

)

print("\nCOMPARACION")

print(

    f"{'Modelo':22s}"

    f"{'Original':>12s}"

    f"{'Nueva':>12s}"

)

anteriores = [

    ("Experimento 6", 52.52, 32.41),

    ("Experimento 9", 51.35, 39.20),

    ("Experimento 10", 54.96, 34.27),

    ("Experimento 11", 46.19, 46.39),

    ("Experimento 12", 50.46, 41.68),

    ("Ensemble candidato", 57.12, 47.72),

    (

        "Experimento 13",

        original["balanced"] * 100,

        nueva["balanced"] * 100

    )

]

for nombre, a, b in anteriores:

    print(

        f"{nombre:22s}"

        f"{a:11.2f}%"

        f"{b:11.2f}%"

    )

print("\nOPTIMIZACION FINALIZADA")

print("Modelos:", MODELS)

print("Resultados:", RESULTS)