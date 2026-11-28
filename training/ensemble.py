import json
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


# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

DATASET = ROOT / "dataset_experimento_9"

MODELS = ROOT / "models" / "experimento_10"

RESULTS = ROOT / "results" / "experimento_10"

MODELS.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

IMG_SIZE = 128
BATCH_SIZE = 16

CLASSES = [
    "calle",
    "desnivel",
    "escalera_baja",
    "escalera_sube",
    "libre",
    "obstaculo"
]

RUTA_6 = ROOT / "models" / "experimento_6"

RUTA_9 = ROOT / "models" / "experimento_9"


# ==========================================
# 2. CARGAR VALIDACION
# ==========================================

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET / "validation",
    class_names=CLASSES,
    image_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    label_mode="int",
    shuffle=False
)

val_ds = val_ds.map(
    lambda x, y: (
        tf.cast(x, tf.float32) / 255.0,
        y
    )
).cache().prefetch(tf.data.AUTOTUNE)


# ==========================================
# 3. CARGAR MODELOS
# ==========================================

print("\nCargando modelo del experimento 6...")

model6 = tf.keras.models.load_model(
    RUTA_6 / "best_model.keras",
    compile=False
)

print("Cargando modelo del experimento 9...")

model9 = tf.keras.models.load_model(
    RUTA_9 / "best_model.keras",
    compile=False
)

# Verificar el orden de las clases.

for ruta in [RUTA_6, RUTA_9]:

    with open(
        ruta / "classes.json",
        encoding="utf-8"
    ) as f:

        clases_modelo = json.load(f)

    assert clases_modelo == CLASSES, (
        f"Orden de clases incompatible: {ruta}"
    )

print("\nModelos cargados correctamente")


# ==========================================
# 4. OBTENER PROBABILIDADES
# ==========================================

print("\nCalculando predicciones...")

y_true = []

probabilidades6 = []

probabilidades9 = []

for imagenes, etiquetas in val_ds:

    p6 = model6(
        imagenes,
        training=False
    ).numpy()

    p9 = model9(
        imagenes,
        training=False
    ).numpy()

    probabilidades6.append(p6)

    probabilidades9.append(p9)

    y_true.extend(
        etiquetas.numpy().tolist()
    )

y_true = np.array(y_true)

P6 = np.concatenate(
    probabilidades6,
    axis=0
)

P9 = np.concatenate(
    probabilidades9,
    axis=0
)

assert len(y_true) == 571

assert P6.shape == P9.shape == (571, 6)

print("Predicciones calculadas correctamente.")


# ==========================================
# 5. EVALUAR MODELOS INDIVIDUALES
# ==========================================

pred6 = np.argmax(P6, axis=1)

pred9 = np.argmax(P9, axis=1)

balanced6 = balanced_accuracy_score(
    y_true,
    pred6
)

balanced9 = balanced_accuracy_score(
    y_true,
    pred9
)

print("\n" + "=" * 65)

print("MODELOS INDIVIDUALES")

print("=" * 65)

print(
    f"Experimento 6: "
    f"{balanced6 * 100:.2f}%"
)

print(
    f"Experimento 9: "
    f"{balanced9 * 100:.2f}%"
)


# ==========================================
# 6. ANALIZAR COMPLEMENTARIEDAD
# ==========================================

correcto6 = pred6 == y_true

correcto9 = pred9 == y_true

ambos_correctos = np.sum(
    correcto6 & correcto9
)

solo6 = np.sum(
    correcto6 & ~correcto9
)

solo9 = np.sum(
    ~correcto6 & correcto9
)

ambos_incorrectos = np.sum(
    ~correcto6 & ~correcto9
)

print("\nCOMPLEMENTARIEDAD")

print(
    "Ambos aciertan:",
    ambos_correctos
)

print(
    "Solo modelo 6 acierta:",
    solo6
)

print(
    "Solo modelo 9 acierta:",
    solo9
)

print(
    "Ambos fallan:",
    ambos_incorrectos
)

# Limite teorico si pudieramos elegir
# siempre el modelo correcto.

oracle_accuracy = np.mean(
    correcto6 | correcto9
)

print(
    f"Accuracy teorica ideal entre ambos: "
    f"{oracle_accuracy * 100:.2f}%"
)


# ==========================================
# 7. PROBAR COMBINACIONES
# ==========================================

resultados = []

print("\n" + "=" * 65)

print("COMBINACIONES DE MODELOS")

print("=" * 65)

print(

    f"{'Peso M6':>10}"

    f"{'Peso M9':>10}"

    f"{'Accuracy':>14}"

    f"{'Balanced':>14}"

    f"{'Macro F1':>14}"

)

print("-" * 65)

for peso6 in np.linspace(0, 1, 21):

    peso9 = 1.0 - peso6

    probabilidades = (

        peso6 * P6

        +

        peso9 * P9

    )

    predicciones = np.argmax(
        probabilidades,
        axis=1
    )

    accuracy = accuracy_score(
        y_true,
        predicciones
    )

    balanced = balanced_accuracy_score(
        y_true,
        predicciones
    )

    macro_f1 = f1_score(
        y_true,
        predicciones,
        average="macro",
        zero_division=0
    )

    resultados.append({

        "peso6": float(peso6),

        "peso9": float(peso9),

        "accuracy": float(accuracy),

        "balanced_accuracy": float(balanced),

        "macro_f1": float(macro_f1)

    })

    print(

        f"{peso6:10.2f}"

        f"{peso9:10.2f}"

        f"{accuracy * 100:13.2f}%"

        f"{balanced * 100:13.2f}%"

        f"{macro_f1 * 100:13.2f}%"

    )


# ==========================================
# 8. SELECCIONAR MEJOR COMBINACION
# ==========================================

mejor = max(

    resultados,

    key=lambda r: (

        r["balanced_accuracy"],

        r["macro_f1"],

        r["accuracy"]

    )

)

peso6 = mejor["peso6"]

peso9 = mejor["peso9"]

P_FINAL = (

    peso6 * P6

    +

    peso9 * P9

)

y_pred = np.argmax(
    P_FINAL,
    axis=1
)


# ==========================================
# 9. RESULTADOS FINALES
# ==========================================

print("\n" + "=" * 65)

print("RESULTADOS FINALES - EXPERIMENTO 10")

print("=" * 65)

print(
    f"Peso modelo 6: {peso6:.2f}"
)

print(
    f"Peso modelo 9: {peso9:.2f}"
)

print(
    f"Accuracy: "
    f"{mejor['accuracy'] * 100:.2f}%"
)

print(
    f"Balanced Accuracy: "
    f"{mejor['balanced_accuracy'] * 100:.2f}%"
)

print(
    f"Macro F1: "
    f"{mejor['macro_f1'] * 100:.2f}%"
)

reporte = classification_report(

    y_true,

    y_pred,

    labels=np.arange(len(CLASSES)),

    target_names=CLASSES,

    digits=4,

    zero_division=0

)

print("\n" + reporte)

with open(

    RESULTS / "reporte.txt",

    "w",

    encoding="utf-8"

) as f:

    f.write(reporte)


# ==========================================
# 10. MATRIZ DE CONFUSION
# ==========================================

fig, ax = plt.subplots(
    figsize=(9, 8)
)

ConfusionMatrixDisplay.from_predictions(

    y_true,

    y_pred,

    labels=np.arange(len(CLASSES)),

    display_labels=CLASSES,

    xticks_rotation=45,

    cmap="Greens",

    ax=ax

)

plt.title(
    "CaminoSeguro - Ensemble Learning"
)

plt.tight_layout()

plt.savefig(

    RESULTS / "confusion_matrix.png",

    dpi=150

)

plt.close()


# ==========================================
# 11. GRAFICA DE COMBINACIONES
# ==========================================

plt.figure(figsize=(10, 6))

plt.plot(

    [r["peso6"] for r in resultados],

    [r["balanced_accuracy"] for r in resultados],

    marker="o",

    label="Balanced Accuracy"

)

plt.plot(

    [r["peso6"] for r in resultados],

    [r["accuracy"] for r in resultados],

    label="Accuracy"

)

plt.axhline(

    y=balanced6,

    linestyle="--",

    label="Experimento 6"

)

plt.axhline(

    y=0.70,

    linestyle=":",

    label="Meta 70%"

)

plt.xlabel(
    "Peso del modelo 6"
)

plt.ylabel(
    "Accuracy"
)

plt.title(
    "Evaluacion de combinaciones"
)

plt.ylim(0, 1)

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(

    RESULTS / "combinaciones.png",

    dpi=150

)

plt.close()


# ==========================================
# 12. GUARDAR MODELO COMBINADO
# ==========================================

if 0 < peso6 < 1:

    entrada = tf.keras.Input(
        shape=(128, 128, 3)
    )

    model6.trainable = False

    model9.trainable = False

    salida6 = model6(
        entrada,
        training=False
    )

    salida9 = model9(
        entrada,
        training=False
    )

    capa6 = tf.keras.layers.Rescaling(

        scale=peso6,

        name="peso_modelo6"

    )(salida6)

    capa9 = tf.keras.layers.Rescaling(

        scale=peso9,

        name="peso_modelo9"

    )(salida9)

    salida = tf.keras.layers.Add()([

        capa6,

        capa9

    ])

    modelo_final = tf.keras.Model(

        entrada,

        salida,

        name="CaminoSeguro_Ensemble"

    )

else:

    modelo_final = (
        model6 if peso6 == 1 else model9
    )

# Verificar que el modelo construido produce
# las mismas probabilidades que la combinacion.

P_VERIFICACION = modelo_final.predict(

    val_ds,

    verbose=0

)

np.testing.assert_allclose(

    P_VERIFICACION,

    P_FINAL,

    rtol=1e-5,

    atol=1e-6

)

modelo_final.save(

    MODELS / "best_model.keras"

)

modelo_final.save(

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


# ==========================================
# 13. GUARDAR RESULTADOS
# ==========================================

resumen = {

    "experimento": 10,

    "metodo": "Ensemble Learning",

    "modelos": [6, 9],

    "transfer_learning": False,

    "entrenamiento_adicional": False,

    "peso_modelo6": peso6,

    "peso_modelo9": peso9,

    "parametros": int(
        modelo_final.count_params()
    ),

    "accuracy_validacion":
        mejor["accuracy"],

    "balanced_accuracy":
        mejor["balanced_accuracy"],

    "macro_f1":
        mejor["macro_f1"],

    "balanced_modelo6":
        float(balanced6),

    "balanced_modelo9":
        float(balanced9),

    "accuracy_teorica_ideal":
        float(oracle_accuracy),

    "meta_70_alcanzada":
        bool(
            mejor["balanced_accuracy"] >= 0.70
        ),

    "combinaciones": resultados,

    "recall_por_clase": {

        clase: float(

            np.mean(
                y_pred[y_true == i] == i
            )

        )

        for i, clase in enumerate(CLASSES)

    }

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
# 14. COMPARACION FINAL
# ==========================================

print("\n" + "=" * 65)

print("COMPARACION FINAL")

print("=" * 65)

print(
    f"Experimento 6: {balanced6 * 100:.2f}%"
)

print(
    f"Experimento 9: {balanced9 * 100:.2f}%"
)

print(

    f"Experimento 10: "

    f"{mejor['balanced_accuracy'] * 100:.2f}%"

)

print(

    f"Parametros totales: "

    f"{modelo_final.count_params():,}"

)

if mejor["balanced_accuracy"] >= 0.70:

    print("\nMETA DEL 70% ALCANZADA")

elif mejor["balanced_accuracy"] > max(
    balanced6, balanced9
):

    print("\nEL ENSEMBLE MEJORA LOS RESULTADOS")

else:

    print("\nNO HAY MEJORA CON EL ENSEMBLE")

print("\nModelo guardado en:")

print(MODELS)

print("\nResultados guardados en:")

print(RESULTS)

print("\nEXPERIMENTO FINALIZADO")