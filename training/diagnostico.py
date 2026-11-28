import json
import csv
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
    confusion_matrix,
    ConfusionMatrixDisplay
)

# ==========================================
# CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "dataset_experimento_11"

RESULTS = ROOT / "results" / "diagnostico"

RESULTS.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 128
BATCH_SIZE = 16

EXPERIMENTOS = [6, 11, 12]

CLASSES = [
    "calle",
    "desnivel",
    "escalera_baja",
    "escalera_sube",
    "libre",
    "obstaculo"
]

N_CLASSES = len(CLASSES)

EXTENSIONES = {
    ".jpg", ".jpeg", ".png", ".bmp"
}

# ==========================================
# CARGAR FOTOGRAFIAS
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

        rutas.extend(archivos)

        etiquetas.extend(
            [i] * len(archivos)
        )

    return rutas, np.array(etiquetas)


# ==========================================
# PREPROCESAMIENTO SEGUN MODELO
# ==========================================

def cargar_imagen(ruta, experimento):

    contenido = tf.io.read_file(str(ruta))

    imagen = tf.io.decode_image(
        contenido,
        channels=3,
        expand_animations=False
    )

    imagen.set_shape([None, None, 3])

    if experimento == 12:

        imagen = tf.image.convert_image_dtype(
            imagen,
            tf.float32
        )

        imagen = tf.image.resize_with_pad(
            imagen,
            IMG_SIZE,
            IMG_SIZE,
            antialias=True
        )

    else:

        imagen = tf.image.resize(
            imagen,
            (IMG_SIZE, IMG_SIZE)
        )

        imagen = imagen / 255.0

    return imagen.numpy()


# ==========================================
# GRAD-CAM
# ==========================================

def crear_modelo_gradcam(modelo):

    convoluciones = [
        capa
        for capa in modelo.layers
        if isinstance(
            capa,
            tf.keras.layers.Conv2D
        )
    ]

    if not convoluciones:

        raise ValueError(
            "No se encontraron capas Conv2D."
        )

    ultima_conv = convoluciones[-1]

    capa_salida = modelo.layers[-1]

    grad_model = tf.keras.Model(
        inputs=modelo.inputs,
        outputs=[
            ultima_conv.output,
            capa_salida.input
        ]
    )

    print(
        "Capa Grad-CAM:",
        ultima_conv.name
    )

    return grad_model, capa_salida


def gradcam(grad_model, capa_salida, imagen, clase):

    entrada = tf.convert_to_tensor(
        imagen[None, ...],
        dtype=tf.float32
    )

    with tf.GradientTape() as tape:

        activaciones, features = grad_model(
            entrada,
            training=False
        )

        logits = tf.matmul(
            features,
            capa_salida.kernel
        )

        if capa_salida.use_bias:

            logits = logits + capa_salida.bias

        score = logits[:, clase]

    gradientes = tape.gradient(
        score,
        activaciones
    )

    if gradientes is None:

        raise RuntimeError(
            "No se pudieron calcular gradientes."
        )

    pesos = tf.reduce_mean(
        gradientes,
        axis=(0, 1, 2)
    )

    mapa = tf.reduce_sum(
        activaciones[0] * pesos,
        axis=-1
    )

    mapa = tf.maximum(mapa, 0)

    mapa = mapa / (
        tf.reduce_max(mapa) + 1e-8
    )

    mapa = tf.image.resize(
        mapa[..., None],
        (IMG_SIZE, IMG_SIZE)
    )

    return mapa.numpy().squeeze()


# ==========================================
# SUPERPONER MAPA DE CALOR
# ==========================================

def superponer(imagen, mapa):

    colores = plt.get_cmap("jet")(
        mapa
    )[..., :3]

    alpha = 0.50 * mapa[..., None]

    resultado = (
        (1.0 - alpha) * imagen
        + alpha * colores
    )

    return np.clip(
        resultado,
        0,
        1
    )


# ==========================================
# GUARDAR ANALISIS DE UNA IMAGEN
# ==========================================

def guardar_gradcam(
    grad_model,
    capa_salida,
    imagen,
    verdadera,
    predicha,
    confianza,
    destino
):

    mapa_pred = gradcam(
        grad_model,
        capa_salida,
        imagen,
        predicha
    )

    mapa_real = gradcam(
        grad_model,
        capa_salida,
        imagen,
        verdadera
    )

    fig, axs = plt.subplots(
        1, 3,
        figsize=(12, 4)
    )

    axs[0].imshow(imagen)

    axs[0].set_title(
        f"Real: {CLASSES[verdadera]}"
    )

    axs[1].imshow(
        superponer(imagen, mapa_pred)
    )

    axs[1].set_title(
        f"Pred: {CLASSES[predicha]}\n"
        f"Score: {confianza * 100:.1f}%"
    )

    axs[2].imshow(
        superponer(imagen, mapa_real)
    )

    axs[2].set_title(
        f"Grad-CAM clase real:\n"
        f"{CLASSES[verdadera]}"
    )

    for ax in axs:

        ax.axis("off")

    fig.suptitle(
        "CORRECTO"
        if verdadera == predicha
        else "INCORRECTO",
        color=(
            "green"
            if verdadera == predicha
            else "red"
        ),
        fontweight="bold"
    )

    plt.tight_layout()

    plt.savefig(
        destino,
        dpi=130
    )

    plt.close(fig)


# ==========================================
# MATRICES DE CONFUSION
# ==========================================

def guardar_matrices(y_true, y_pred, carpeta):

    for normalizar in [None, "true"]:

        fig, ax = plt.subplots(
            figsize=(9, 8)
        )

        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            labels=np.arange(N_CLASSES),
            display_labels=CLASSES,
            normalize=normalizar,
            values_format=(
                ".2f"
                if normalizar
                else "d"
            ),
            cmap="Greens",
            xticks_rotation=45,
            ax=ax
        )

        nombre = (
            "confusion_normalizada.png"
            if normalizar
            else "confusion.png"
        )

        plt.tight_layout()

        plt.savefig(
            carpeta / nombre,
            dpi=150
        )

        plt.close(fig)


# ==========================================
# ANALIZAR MODELO
# ==========================================

def analizar(experimento, conjunto):

    print("\n" + "=" * 65)

    print(
        f"MODELO {experimento} | "
        f"{conjunto.upper()}"
    )

    print("=" * 65)

    carpeta = (
        RESULTS
        / f"experimento_{experimento}"
        / conjunto
    )

    carpeta.mkdir(
        parents=True,
        exist_ok=True
    )

    ruta_modelo = (
        ROOT
        / "models"
        / f"experimento_{experimento}"
        / "best_model.keras"
    )

    modelo = tf.keras.models.load_model(
        ruta_modelo,
        compile=False
    )

    with open(
        ruta_modelo.parent / "classes.json",
        encoding="utf-8"
    ) as f:

        assert json.load(f) == CLASSES, (
            "Orden de clases incompatible."
        )

    rutas, y_true = recopilar(conjunto)

    if not rutas:

        raise ValueError(
            f"No hay imagenes en {conjunto}"
        )

    imagenes = np.stack([
        cargar_imagen(
            ruta,
            experimento
        )
        for ruta in rutas
    ])

    probabilidades = modelo.predict(
        imagenes,
        batch_size=BATCH_SIZE,
        verbose=0
    )

    y_pred = np.argmax(
        probabilidades,
        axis=1
    )

    confianza = np.max(
        probabilidades,
        axis=1
    )

    correctos = y_true == y_pred

    print(
        "Accuracy:",
        f"{accuracy_score(y_true, y_pred) * 100:.2f}%"
    )

    print(
        "Balanced Accuracy:",
        f"{balanced_accuracy_score(y_true, y_pred) * 100:.2f}%"
    )

    reporte = classification_report(
        y_true,
        y_pred,
        labels=np.arange(N_CLASSES),
        target_names=CLASSES,
        digits=4,
        zero_division=0
    )

    print(reporte)

    (carpeta / "reporte.txt").write_text(
        reporte,
        encoding="utf-8"
    )

    # ======================================
    # GUARDAR PREDICCIONES INDIVIDUALES
    # ======================================

    with open(
        carpeta / "predicciones.csv",
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "archivo",
            "clase_real",
            "clase_predicha",
            "confianza",
            "correcto"
        ] + [
            f"p_{clase}"
            for clase in CLASSES
        ])

        for i, ruta in enumerate(rutas):

            writer.writerow([
                str(ruta.relative_to(DATASET)),
                CLASSES[y_true[i]],
                CLASSES[y_pred[i]],
                float(confianza[i]),
                bool(correctos[i])
            ] + probabilidades[i].tolist())

    # ======================================
    # ERRORES MAS FRECUENTES
    # ======================================

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(N_CLASSES)
    )

    confusiones = []

    for i in range(N_CLASSES):

        for j in range(N_CLASSES):

            if i != j and cm[i, j] > 0:

                confusiones.append((
                    CLASSES[i],
                    CLASSES[j],
                    int(cm[i, j])
                ))

    confusiones.sort(
        key=lambda x: x[2],
        reverse=True
    )

    print("\nCONFUSIONES MAS FRECUENTES")

    for real, pred, cantidad in confusiones[:10]:

        print(
            f"{real:18s} -> "
            f"{pred:18s}: "
            f"{cantidad}"
        )

    guardar_matrices(
        y_true,
        y_pred,
        carpeta
    )

    # ======================================
    # ERRORES CON ALTA CONFIANZA
    # ======================================

    errores_seguros = np.sum(
        (~correctos)
        & (confianza >= 0.80)
    )

    print(
        "\nErrores con score >= 80%:",
        errores_seguros
    )

    # ======================================
    # GRAD-CAM POR CLASE
    # ======================================

    grad_model, capa_salida = (
        crear_modelo_gradcam(modelo)
    )

    for clase in range(N_CLASSES):

        carpeta_clase = (
            carpeta
            / CLASSES[clase]
        )

        carpeta_clase.mkdir(
            exist_ok=True
        )

        indices_correctos = np.where(
            (y_true == clase)
            & correctos
        )[0]

        indices_errores = np.where(
            (y_true == clase)
            & (~correctos)
        )[0]

        # Tres aciertos y tres errores
        # con mayor confianza por clase.

        indices_correctos = sorted(
            indices_correctos,
            key=lambda i: confianza[i],
            reverse=True
        )[:3]

        indices_errores = sorted(
            indices_errores,
            key=lambda i: confianza[i],
            reverse=True
        )[:3]

        seleccion = (
            indices_correctos
            + indices_errores
        )

        for i in seleccion:

            estado = (
                "correcto"
                if correctos[i]
                else "error"
            )

            nombre = (
                f"{estado}_{i:04d}_"
                f"{CLASSES[y_pred[i]]}.jpg"
            )

            guardar_gradcam(
                grad_model,
                capa_salida,
                imagenes[i],
                y_true[i],
                y_pred[i],
                confianza[i],
                carpeta_clase / nombre
            )

    print(
        "\nDiagnostico guardado en:",
        carpeta
    )

    del grad_model
    del modelo

    tf.keras.backend.clear_session()


# ==========================================
# EJECUCION
# ==========================================

if __name__ == "__main__":

    for experimento in EXPERIMENTOS:

        for conjunto in [
            "validation",
            "validation_nueva"
        ]:

            analizar(
                experimento,
                conjunto
            )

    print("\n" + "=" * 65)

    print("DIAGNOSTICO FINALIZADO")

    print("=" * 65)

    print("Resultados:", RESULTS)