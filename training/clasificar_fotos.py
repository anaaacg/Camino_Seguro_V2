import sys
import json
import shutil

from pathlib import Path

from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QProgressBar,
    QFileDialog,
    QMessageBox
)

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap, QShortcut, QKeySequence, QImageReader


# ==========================================
# CONFIGURACION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

ORIGEN = ROOT / "nuevas_fotos"

DESTINO = ROOT / "fotos_clasificadas"

PROGRESO = DESTINO / "progreso.json"

CLASES = {
    "1": "calle",
    "2": "desnivel",
    "3": "escalera_baja",
    "4": "escalera_sube",
    "5": "libre",
    "6": "obstaculo",
    "0": "descartadas"
}

NOMBRES = {
    "1": "Calle",
    "2": "Desnivel",
    "3": "Escalera baja",
    "4": "Escalera sube",
    "5": "Libre",
    "6": "Obstáculo",
    "0": "Descartar"
}

COLORES = {
    "1": "#346a96",
    "2": "#b17c32",
    "3": "#a55050",
    "4": "#7860a8",
    "5": "#287c5a",
    "6": "#b55b36"
}

EXTENSIONES = {
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".bmp"
}


# ==========================================
# CLASIFICADOR
# ==========================================

class Clasificador(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "CaminoSeguro IA - Clasificador"
        )

        self.resize(1100, 850)

        self.setMinimumSize(800, 650)

        self.origen = ORIGEN

        self.archivos = []

        self.indice = 0

        self.registro = {}

        self.historial = []

        self.pixmap_original = None

        self.botones = {}

        self.atajos = []

        for clase in CLASES.values():

            (DESTINO / clase).mkdir(
                parents=True,
                exist_ok=True
            )

        self.crear_interfaz()

        self.configurar_teclas()

        self.cargar_progreso()

        if self.origen.exists():

            self.cargar_archivos()

        else:

            self.seleccionar_carpeta()


    # ======================================
    # INTERFAZ
    # ======================================

    def crear_interfaz(self):

        central = QWidget()

        self.setCentralWidget(central)

        central.setStyleSheet("""
            QWidget {
                background-color: #101b17;
                color: #ffffff;
                font-family: Segoe UI;
                font-size: 14px;
            }

            QPushButton {
                border: none;
                border-radius: 8px;
                padding: 12px;
                background-color: #253c31;
                color: white;
                font-weight: bold;
            }

            QPushButton:hover {
                background-color: #38634e;
            }

            QPushButton:pressed {
                background-color: #173c2a;
            }

            QProgressBar {
                background-color: #253c31;
                border: none;
                border-radius: 5px;
                text-align: center;
            }

            QProgressBar::chunk {
                background-color: #50b88b;
                border-radius: 5px;
            }
        """)

        layout = QVBoxLayout(central)

        layout.setContentsMargins(
            25, 15, 25, 15
        )

        layout.setSpacing(10)

        # ENCABEZADO

        encabezado = QHBoxLayout()

        titulo = QLabel("CaminoSeguro IA")

        titulo.setStyleSheet("""
            font-size: 28px;
            font-weight: bold;
            color: #8be0b7;
        """)

        encabezado.addWidget(titulo)

        encabezado.addStretch()

        btn_abrir = QPushButton(
            "Abrir carpeta"
        )

        btn_abrir.clicked.connect(
            self.seleccionar_carpeta
        )

        encabezado.addWidget(btn_abrir)

        layout.addLayout(encabezado)

        # PROGRESO

        self.lbl_progreso = QLabel(
            "Cargando fotografías..."
        )

        self.lbl_progreso.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.lbl_progreso.setStyleSheet("""
            color: #a5bdb1;
            font-size: 15px;
        """)

        layout.addWidget(self.lbl_progreso)

        self.barra = QProgressBar()

        self.barra.setRange(0, 100)

        self.barra.setFixedHeight(10)

        self.barra.setTextVisible(False)

        layout.addWidget(self.barra)

        # IMAGEN

        self.lbl_imagen = QLabel()

        self.lbl_imagen.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.lbl_imagen.setMinimumSize(
            100, 250
        )

        self.lbl_imagen.setStyleSheet("""
            background-color: #192b23;
            border: 1px solid #31483c;
            border-radius: 12px;
            font-size: 24px;
        """)

        from PySide6.QtWidgets import QSizePolicy

        self.lbl_imagen.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Ignored
        )

        layout.addWidget(
            self.lbl_imagen,
            stretch=1
        )

        # NOMBRE DE ARCHIVO

        self.lbl_nombre = QLabel("")

        self.lbl_nombre.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.lbl_nombre.setStyleSheet("""
            color: #a5bdb1;
            font-size: 12px;
        """)

        layout.addWidget(self.lbl_nombre)

        # BOTONES DE CLASIFICACION

        grid = QGridLayout()

        grid.setSpacing(8)

        for i, tecla in enumerate(
            ["1", "2", "3", "4", "5", "6"]
        ):

            boton = QPushButton(
                f"[{tecla}] {NOMBRES[tecla]}"
            )

            boton.setMinimumHeight(55)

            boton.setStyleSheet(f"""
                QPushButton {{
                    background-color: {COLORES[tecla]};
                    color: white;
                    border-radius: 8px;
                    font-size: 16px;
                    font-weight: bold;
                }}

                QPushButton:hover {{
                    border: 2px solid white;
                }}
            """)

            boton.setFocusPolicy(
                Qt.FocusPolicy.NoFocus
            )

            boton.clicked.connect(

                lambda checked=False, t=tecla:
                    self.clasificar(t)

            )

            grid.addWidget(
                boton,
                i // 3,
                i % 3
            )

            self.botones[tecla] = boton

        layout.addLayout(grid)

        # CONTROLES INFERIORES

        controles = QHBoxLayout()

        btn_deshacer = QPushButton(
            "← Deshacer"
        )

        btn_deshacer.clicked.connect(
            self.deshacer
        )

        btn_descartar = QPushButton(
            "[0] Descartar"
        )

        btn_descartar.setStyleSheet("""
            background-color: #623c3c;
            color: white;
            border-radius: 8px;
            padding: 12px;
        """)

        btn_descartar.clicked.connect(
            lambda: self.clasificar("0")
        )

        btn_omitir = QPushButton(
            "Omitir →"
        )

        btn_omitir.clicked.connect(
            self.siguiente
        )

        for boton in [
            btn_deshacer,
            btn_descartar,
            btn_omitir
        ]:

            boton.setFocusPolicy(
                Qt.FocusPolicy.NoFocus
            )

            controles.addWidget(boton)

        layout.addLayout(controles)

        # CONTEO POR CLASE

        self.lbl_conteo = QLabel("")

        self.lbl_conteo.setAlignment(
            Qt.AlignmentFlag.AlignCenter
        )

        self.lbl_conteo.setWordWrap(True)

        self.lbl_conteo.setStyleSheet("""
            color: #a5bdb1;
            font-size: 13px;
        """)

        layout.addWidget(self.lbl_conteo)


    # ======================================
    # ATAJOS DE TECLADO
    # ======================================

    def configurar_teclas(self):

        for tecla in CLASES:

            atajo = QShortcut(
                QKeySequence(tecla),
                self
            )

            atajo.setAutoRepeat(False)

            atajo.activated.connect(

                lambda t=tecla:
                    self.clasificar(t)

            )

            self.atajos.append(atajo)

        acciones = [
            ("Right", self.siguiente),
            ("Left", self.deshacer),
            ("Ctrl+Z", self.deshacer)
        ]

        for tecla, accion in acciones:

            atajo = QShortcut(
                QKeySequence(tecla),
                self
            )

            atajo.setAutoRepeat(False)

            atajo.activated.connect(accion)

            self.atajos.append(atajo)


    # ======================================
    # SELECCIONAR CARPETA
    # ======================================

    def seleccionar_carpeta(self):

        carpeta = QFileDialog.getExistingDirectory(
            self,
            "Selecciona la carpeta de fotografías",
            str(ROOT)
        )

        if carpeta:

            self.origen = Path(carpeta)

            self.cargar_archivos()


    # ======================================
    # CARGAR ARCHIVOS
    # ======================================

    def cargar_archivos(self):

        self.archivos = sorted([

            ruta

            for ruta in self.origen.rglob("*")

            if ruta.is_file()

            and ruta.suffix.lower()
                in EXTENSIONES

            and DESTINO.resolve()
                not in ruta.resolve().parents

        ])

        self.indice = 0

        print(
            f"Fotografías encontradas: "
            f"{len(self.archivos)}"
        )

        self.mostrar_imagen()


    # ======================================
    # CARGAR PROGRESO
    # ======================================

    def cargar_progreso(self):

        if not PROGRESO.exists():

            return

        try:

            datos = json.loads(

                PROGRESO.read_text(
                    encoding="utf-8"
                )

            )

            self.registro = datos.get(
                "registro", {}
            )

            self.historial = datos.get(
                "historial", []
            )

            print(
                "Progreso anterior recuperado."
            )

        except Exception as error:

            QMessageBox.warning(

                self,

                "Advertencia",

                f"No se pudo cargar el progreso:\n"
                f"{error}"

            )


    # ======================================
    # GUARDAR PROGRESO
    # ======================================

    def guardar_progreso(self):

        datos = {

            "registro": self.registro,

            "historial": self.historial

        }

        temporal = PROGRESO.with_suffix(
            ".tmp"
        )

        temporal.write_text(

            json.dumps(
                datos,
                indent=4,
                ensure_ascii=False
            ),

            encoding="utf-8"

        )

        temporal.replace(PROGRESO)


    # ======================================
    # MOSTRAR FOTOGRAFIA
    # ======================================

    def mostrar_imagen(self):

        total = len(self.archivos)

        if total == 0:

            self.pixmap_original = None

            self.lbl_imagen.clear()

            self.lbl_imagen.setText(
                "No se encontraron fotografías."
            )

            self.lbl_nombre.setText("")

            self.actualizar_conteo()

            return

        # Buscar la siguiente foto pendiente.

        pendientes = [

            i

            for i, ruta
            in enumerate(self.archivos)

            if str(ruta.resolve())
                not in self.registro

        ]

        if not pendientes:

            self.indice = total

            self.pixmap_original = None

            self.lbl_imagen.clear()

            self.lbl_imagen.setText(
                "¡CLASIFICACIÓN COMPLETADA!"
            )

            self.lbl_nombre.setText(
                str(DESTINO)
            )

            self.actualizar_conteo()

            return

        siguientes = [

            i

            for i in pendientes

            if i >= self.indice

        ]

        if siguientes:

            self.indice = siguientes[0]

        else:

            self.indice = pendientes[0]

        ruta = self.archivos[self.indice]

        lector = QImageReader(str(ruta))

        lector.setAutoTransform(True)

        imagen = lector.read()

        self.pixmap_original = (
            QPixmap.fromImage(imagen)
        )

        if self.pixmap_original.isNull():

            self.pixmap_original = None

            self.lbl_imagen.clear()

            self.lbl_imagen.setText(
                "No se pudo abrir la fotografía."
            )

        else:

            self.actualizar_imagen()

        self.lbl_nombre.setText(
            ruta.name
        )

        self.actualizar_conteo()


    # ======================================
    # AJUSTAR TAMAÑO DE IMAGEN
    # ======================================

    def actualizar_imagen(self):

        if self.pixmap_original is None:

            return

        ancho = max(
            1,
            self.lbl_imagen.width() - 15
        )

        alto = max(
            1,
            self.lbl_imagen.height() - 15
        )

        imagen = self.pixmap_original.scaled(

            ancho,

            alto,

            Qt.AspectRatioMode.KeepAspectRatio,

            Qt.TransformationMode.SmoothTransformation

        )

        self.lbl_imagen.setPixmap(imagen)


    def resizeEvent(self, evento):

        super().resizeEvent(evento)

        if hasattr(self, "lbl_imagen"):

            self.actualizar_imagen()


    # ======================================
    # CLASIFICAR FOTOGRAFIA
    # ======================================

    def clasificar(self, tecla):

        if self.indice >= len(self.archivos):

            return

        ruta = self.archivos[self.indice]

        clave = str(ruta.resolve())

        if clave in self.registro:

            return

        clase = CLASES[tecla]

        if (
            self.pixmap_original is None
            and tecla != "0"
        ):

            return

        carpeta = DESTINO / clase

        destino = carpeta / ruta.name

        contador = 1

        # Evitar sobrescribir archivos.

        while destino.exists():

            destino = carpeta / (

                f"{ruta.stem}_{contador}"
                f"{ruta.suffix}"

            )

            contador += 1

        entrada = {

            "original": clave,

            "destino": str(destino.resolve()),

            "clase": clase

        }

        try:

            shutil.copy2(
                ruta,
                destino
            )

            self.registro[clave] = entrada

            self.historial.append(entrada)

            self.guardar_progreso()

        except Exception as error:

            self.registro.pop(clave, None)

            if (
                self.historial
                and self.historial[-1] == entrada
            ):

                self.historial.pop()

            if destino.exists():

                destino.unlink()

            QMessageBox.critical(
                self,
                "Error",
                str(error)
            )

            return

        print(
            f"{ruta.name} -> {clase}"
        )

        self.indice += 1

        self.mostrar_imagen()


    # ======================================
    # OMITIR FOTOGRAFIA
    # ======================================

    def siguiente(self):

        if not self.archivos:

            return

        self.indice += 1

        self.mostrar_imagen()


    # ======================================
    # DESHACER CLASIFICACION
    # ======================================

    def deshacer(self):

        if not self.historial:

            return

        entrada = self.historial[-1]

        original = entrada["original"]

        indices = [

            i

            for i, ruta
            in enumerate(self.archivos)

            if str(ruta.resolve()) == original

        ]

        if not indices:

            QMessageBox.information(

                self,

                "Deshacer",

                "La última clasificación pertenece "
                "a otra carpeta."

            )

            return

        destino = Path(
            entrada["destino"]
        )

        try:

            if destino.exists():

                destino.unlink()

            self.historial.pop()

            self.registro.pop(
                original, None
            )

            self.guardar_progreso()

        except Exception as error:

            QMessageBox.critical(
                self,
                "Error",
                str(error)
            )

            return

        self.indice = indices[0]

        self.mostrar_imagen()


    # ======================================
    # ESTADISTICAS
    # ======================================

    def actualizar_conteo(self):

        total = len(self.archivos)

        conteos = {

            clase: 0

            for clase in CLASES.values()

        }

        procesadas = 0

        for ruta in self.archivos:

            clave = str(ruta.resolve())

            if clave in self.registro:

                clase = self.registro[clave][
                    "clase"
                ]

                conteos[clase] += 1

                procesadas += 1

        porcentaje = (

            procesadas / total * 100

            if total else 0

        )

        self.barra.setValue(
            int(porcentaje)
        )

        self.lbl_progreso.setText(

            f"Foto "
            f"{min(self.indice + 1, total)}"
            f" de {total}"

            f"   |   Procesadas: "
            f"{procesadas}/{total}"

            f"   |   {porcentaje:.1f}%"

        )

        for tecla, boton in self.botones.items():

            clase = CLASES[tecla]

            boton.setText(

                f"[{tecla}] "
                f"{NOMBRES[tecla]}"

                f" ({conteos[clase]})"

            )

        resumen = "   |   ".join([

            f"{NOMBRES[tecla]}: "
            f"{conteos[clase]}"

            for tecla, clase in CLASES.items()

        ])

        self.lbl_conteo.setText(
            resumen
        )


# ==========================================
# EJECUTAR PROGRAMA
# ==========================================

if __name__ == "__main__":

    app = QApplication(sys.argv)

    ventana = Clasificador()

    ventana.showMaximized()

    ventana.actualizar_imagen()

    sys.exit(app.exec())