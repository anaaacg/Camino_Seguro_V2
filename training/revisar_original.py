from pathlib import Path
import cv2
import numpy as np
import json

# ==========================================
# 1. CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

ORIGEN = ROOT / "dataset_split" / "train"
REGISTRO = ROOT / "results" / "revision_original.json"

REGISTRO.parent.mkdir(exist_ok=True)

CLASES = [
    "calle",
    "desnivel",
    "escalera_baja",
    "escalera_sube",
    "libre",
    "obstaculo"
]

POR_GRUPO = 20
COLUMNAS = 5
FILAS = 4

ANCHO = 1100
ALTO = 880

CELDA_W = 210
CELDA_H = 180

VENTANA = "CaminoSeguro - Revision original"

# ==========================================
# 2. RECUPERAR PROGRESO
# ==========================================

if REGISTRO.exists():
    with open(REGISTRO, "r", encoding="utf-8") as f:
        decisiones = json.load(f)
else:
    decisiones = {}

def guardar():
    temporal = REGISTRO.with_suffix(".tmp")

    with open(temporal, "w", encoding="utf-8") as f:
        json.dump(decisiones, f, indent=4)

    temporal.replace(REGISTRO)

def clave(archivo):
    return archivo.relative_to(ORIGEN).as_posix()

# ==========================================
# 3. ORGANIZAR FOTOGRAFIAS
# ==========================================

grupos = []
total = 0

for clase in CLASES:

    carpeta = ORIGEN / clase

    imagenes = sorted(
        carpeta.glob("*.jpg"),
        key=lambda x: (
            0, int(x.stem)
        ) if x.stem.isdigit() else (
            1, x.stem
        )
    )

    total += len(imagenes)

    pendientes = [
        img for img in imagenes
        if clave(img) not in decisiones
    ]

    for i in range(0, len(pendientes), POR_GRUPO):

        grupos.append((
            clase,
            pendientes[i:i + POR_GRUPO]
        ))

print("Total de imagenes:", total)
print("Revisadas:", len(decisiones))
print("Grupos pendientes:", len(grupos))

if not grupos:
    print("No hay imagenes pendientes.")
    raise SystemExit

# ==========================================
# 4. VARIABLES DE LA INTERFAZ
# ==========================================

indice = 0
seleccionadas = set()
clase_destino = None
mensaje = ""
confirmar_k = False

# ==========================================
# 5. FUNCIONES DE DIBUJO
# ==========================================

def texto(canvas, contenido, x, y,
          escala=0.6, color=(255, 255, 255)):

    cv2.putText(
        canvas,
        contenido,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        escala,
        color,
        1,
        cv2.LINE_AA
    )

def dibujar():

    canvas = np.full(
        (ALTO, ANCHO, 3),
        (28, 28, 28),
        dtype=np.uint8
    )

    clase, archivos = grupos[indice]

    texto(
        canvas,
        f"CLASE: {clase.upper()}",
        15, 25, 0.8
    )

    texto(
        canvas,
        f"Grupo: {indice + 1}/{len(grupos)}",
        800, 25
    )

    texto(
        canvas,
        f"Revisadas: {len(decisiones)}/{total}",
        15, 50
    )

    texto(
        canvas,
        f"Seleccionadas: {len(seleccionadas)}",
        400, 50
    )

    destino = clase_destino or "Sin elegir"

    texto(
        canvas,
        f"Nueva clase: {destino}",
        750, 50
    )

    for i, archivo in enumerate(archivos):

        fila = i // COLUMNAS
        columna = i % COLUMNAS

        x = 15 + columna * CELDA_W
        y = 65 + fila * CELDA_H

        imagen = cv2.imread(str(archivo))

        if imagen is not None:

            h, w = imagen.shape[:2]

            escala = min(190 / w, 150 / h)

            nuevo_w = max(1, int(w * escala))
            nuevo_h = max(1, int(h * escala))

            imagen = cv2.resize(
                imagen,
                (nuevo_w, nuevo_h)
            )

            px = x + (190 - nuevo_w) // 2
            py = y + (150 - nuevo_h) // 2

            canvas[
                py:py + nuevo_h,
                px:px + nuevo_w
            ] = imagen

        else:
            texto(
                canvas,
                "Imagen invalida",
                x + 10, y + 75
            )

        if i in seleccionadas:
            color = (0, 255, 0)
            grosor = 4
        else:
            color = (100, 100, 100)
            grosor = 1

        cv2.rectangle(
            canvas,
            (x, y),
            (x + 190, y + 150),
            color,
            grosor
        )

        texto(
            canvas,
            f"{i + 1}. {archivo.name[:20]}",
            x, y + 166, 0.43
        )

    texto(
        canvas,
        "A: Aprobar | R: Rechazar | K: Conservar seleccion",
        15, 800
    )

    texto(
        canvas,
        "C: Reclasificar | S: Saltar | 0: Deseleccionar | Q: Salir",
        15, 823
    )

    texto(
        canvas,
        "1: Calle | 2: Desnivel | 3: Esc. baja | 4: Esc. sube | 5: Libre | 6: Obstaculo",
        15, 846, 0.52
    )

    texto(
        canvas,
        mensaje,
        15, 870, 0.55,
        (0, 220, 255)
    )

    return canvas

# ==========================================
# 6. SELECCION CON EL RATON
# ==========================================

def mouse(event, x, y, flags, param):

    global confirmar_k, mensaje

    if event != cv2.EVENT_LBUTTONDOWN:
        return

    if x < 15 or y < 65:
        return

    columna = (x - 15) // CELDA_W
    fila = (y - 65) // CELDA_H

    if not (
        0 <= columna < COLUMNAS
        and 0 <= fila < FILAS
    ):
        return

    if (x - 15) % CELDA_W > 190:
        return

    if (y - 65) % CELDA_H > 150:
        return

    posicion = fila * COLUMNAS + columna

    archivos = grupos[indice][1]

    if posicion >= len(archivos):
        return

    if posicion in seleccionadas:
        seleccionadas.remove(posicion)
    else:
        seleccionadas.add(posicion)

    confirmar_k = False
    mensaje = ""

cv2.namedWindow(VENTANA, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(VENTANA, mouse)

# ==========================================
# 7. REGISTRAR DECISIONES
# ==========================================

def registrar(archivo, estado, clase):

    decisiones[clave(archivo)] = {
        "estado": estado,
        "clase": clase
    }

# ==========================================
# 8. BUCLE PRINCIPAL
# ==========================================

while indice < len(grupos):

    clase, archivos = grupos[indice]

    cv2.imshow(VENTANA, dibujar())

    tecla = cv2.waitKey(50) & 0xFF

    if cv2.getWindowProperty(
        VENTANA, cv2.WND_PROP_VISIBLE
    ) < 1:
        break

    if tecla == 255:
        continue

    if tecla not in (ord("k"), ord("K")):
        confirmar_k = False

    avanzar = False

    objetivos = (
        sorted(seleccionadas)
        if seleccionadas
        else list(range(len(archivos)))
    )

    # APROBAR
    if tecla in (ord("a"), ord("A")):

        for i in objetivos:
            registrar(
                archivos[i],
                "aprobada",
                clase
            )

        guardar()
        avanzar = True

    # RECHAZAR
    elif tecla in (ord("r"), ord("R")):

        for i in objetivos:
            registrar(
                archivos[i],
                "rechazada",
                clase
            )

        guardar()
        avanzar = True

    # CONSERVAR SOLO LAS SELECCIONADAS
    elif tecla in (ord("k"), ord("K")):

        if not seleccionadas:

            mensaje = "Selecciona primero las imagenes que quieres conservar."

        elif not confirmar_k:

            confirmar_k = True

            mensaje = (
                "Pulsa K nuevamente para conservar "
                "solo las seleccionadas."
            )

        else:

            for i, archivo in enumerate(archivos):

                estado = (
                    "aprobada"
                    if i in seleccionadas
                    else "rechazada"
                )

                registrar(archivo, estado, clase)

            guardar()
            avanzar = True

    # ELEGIR NUEVA CLASE
    elif ord("1") <= tecla <= ord("6"):

        clase_destino = CLASES[
            tecla - ord("1")
        ]

        mensaje = f"Clase elegida: {clase_destino}"

    # RECLASIFICAR
    elif tecla in (ord("c"), ord("C")):

        if clase_destino is None:

            mensaje = "Elige una clase del 1 al 6."

        elif not seleccionadas:

            mensaje = "Selecciona las imagenes que quieres reclasificar."

        else:

            for i in objetivos:

                registrar(
                    archivos[i],
                    "reclasificada",
                    clase_destino
                )

            guardar()
            avanzar = True

    # DESELECCIONAR
    elif tecla == ord("0"):

        seleccionadas.clear()
        mensaje = ""

    # SALTAR GRUPO
    elif tecla in (ord("s"), ord("S")):

        indice += 1

        seleccionadas.clear()
        clase_destino = None
        mensaje = ""

        continue

    # SALIR
    elif tecla in (ord("q"), ord("Q"), 27):

        guardar()
        break

    # ACTUALIZAR GRUPO
    if avanzar:

        restantes = [
            archivo for archivo in archivos
            if clave(archivo) not in decisiones
        ]

        if restantes:
            grupos[indice] = (clase, restantes)
        else:
            indice += 1

        seleccionadas.clear()
        clase_destino = None
        confirmar_k = False
        mensaje = ""

# ==========================================
# 9. RESUMEN FINAL
# ==========================================

guardar()
cv2.destroyAllWindows()

aprobadas = sum(
    d["estado"] == "aprobada"
    for d in decisiones.values()
)

rechazadas = sum(
    d["estado"] == "rechazada"
    for d in decisiones.values()
)

reclasificadas = sum(
    d["estado"] == "reclasificada"
    for d in decisiones.values()
)

print("\n===== RESUMEN DE REVISION =====")

print("Total:", total)
print("Aprobadas:", aprobadas)
print("Rechazadas:", rechazadas)
print("Reclasificadas:", reclasificadas)
print("Pendientes:", total - len(decisiones))

print("\nProgreso guardado correctamente.")