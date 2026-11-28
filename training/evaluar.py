
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    balanced_accuracy_score
)

# 1. RUTAS DEL PROYECTO

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
DATASET = ROOT / "dataset_split"

# 2. CARGAR CLASES Y MODELO

with open(MODELS / "classes.json") as f:
    classes = json.load(f)

model = tf.keras.models.load_model(
    MODELS / "best_model.keras",
    compile=False
)

# 3. CARGAR DATOS DE VALIDACION

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET / "validation",
    class_names=classes,
    image_size=(128, 128),
    batch_size=32,
    label_mode="int",
    shuffle=False
)

# 4. OBTENER RESPUESTAS REALES

y_true = np.concatenate([
    labels.numpy()
    for _, labels in val_ds
])

# 5. NORMALIZAR IMAGENES

val_ds = val_ds.map(
    lambda images, labels: (images / 255.0, labels)
)

# 6. REALIZAR PREDICCIONES

probabilities = model.predict(val_ds)

y_pred = np.argmax(probabilities, axis=1)

# 7. MOSTRAR RESULTADOS

report = classification_report(
    y_true,
    y_pred,
    labels=list(range(len(classes))),
    target_names=classes,
    digits=4,
    zero_division=0
)

print("\nREPORTE DE CLASIFICACION\n")
print(report)

print("Balanced accuracy:",
      balanced_accuracy_score(y_true, y_pred))

print("\nDISTRIBUCION DE PREDICCIONES")

for i, name in enumerate(classes):
    cantidad = np.sum(y_pred == i)
    print(f"{name}: {cantidad}")

# 8. MATRIZ DE CONFUSION

cm = confusion_matrix(
    y_true,
    y_pred,
    labels=list(range(len(classes)))
)

fig, ax = plt.subplots(figsize=(10, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=classes
)

display.plot(
    cmap="Blues",
    ax=ax,
    xticks_rotation=45
)

plt.title("CaminoSeguro V2 - Matriz de confusion")
plt.tight_layout()

plt.savefig(
    RESULTS / "matriz_confusion.png",
    dpi=200
)

plt.close()

# 9. GUARDAR REPORTE

with open(
    RESULTS / "reporte_validacion.txt",
    "w",
    encoding="utf-8"
) as f:
    f.write(report)
    f.write(
        "\nBalanced accuracy: "
        + str(balanced_accuracy_score(y_true, y_pred))
    )

print("\nEVALUACION FINALIZADA")
print("Resultados guardados en results/")
