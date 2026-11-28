# CaminoSeguro IA V2

> Inteligencia artificial al servicio de la accesibilidad.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![JavaScript](https://img.shields.io/badge/JavaScript-F7DF1E?logo=javascript&logoColor=black)
![PWA](https://img.shields.io/badge/PWA-Offline-208064)
![Deep Learning](https://img.shields.io/badge/Deep_Learning-CNN-purple)
![Estado](https://img.shields.io/badge/Estado-Prototipo_académico-208064)

## Descripción

CaminoSeguro IA V2 es un prototipo de asistencia para personas con discapacidad visual que utiliza visión por computadora y redes neuronales para reconocer posibles peligros en el entorno peatonal y comunicarlos mediante alertas por voz.

El sistema utiliza la cámara del celular y un conjunto de cinco redes neuronales convolucionales entrenadas desde cero. Las predicciones se realizan directamente en el dispositivo, sin depender de un servidor externo ni de una conexión permanente a internet.

El proyecto se encuentra especializado en el reconocimiento de situaciones dentro de las instalaciones universitarias.

**Desarrollado por:** Ana Cabrera Gutiérrez.

**Carrera:** Ingeniería en Inteligencia Artificial.

**Universidad:** Universidad Católica Boliviana «San Pablo», sede Santa Cruz.

**Año:** 2026.

> [!WARNING]
> CaminoSeguro IA es un prototipo académico experimental. No reemplaza el bastón blanco, los perros guía ni otras herramientas de asistencia. No garantiza que un camino sea seguro.

---

## Tabla de contenidos

- [Planteamiento del problema](#planteamiento-del-problema)
- [Objetivos](#objetivos)
- [Funcionalidades](#funcionalidades)
- [Demostración](#demostración)
- [Arquitectura del sistema](#arquitectura-del-sistema)
- [Dataset](#dataset)
- [Preparación de los datos](#preparación-de-los-datos)
- [Arquitectura neuronal](#arquitectura-neuronal)
- [Entrenamiento](#entrenamiento)
- [Ensemble Learning](#ensemble-learning)
- [Resultados](#resultados)
- [Grad-CAM](#grad-cam)
- [Sensores y geometría](#sensores-y-geometría)
- [Funcionamiento offline](#funcionamiento-offline)
- [Tecnologías utilizadas](#tecnologías-utilizadas)
- [Estructura del proyecto](#estructura-del-proyecto)
- [Limitaciones](#limitaciones)
- [Trabajo futuro](#trabajo-futuro)
- [Documentación científica](#documentación-científica)
- [Instalación y ejecución](#instalación-y-ejecución)
- [Autora](#autora)

---

## Planteamiento del problema

Para una persona con discapacidad visual, desplazarse por espacios donde existen obstáculos, escaleras, desniveles o zonas de circulación vehicular puede representar una dificultad.

Aunque existen herramientas tradicionales de asistencia, los avances en inteligencia artificial y las capacidades de los celulares permiten explorar nuevas alternativas de apoyo.

CaminoSeguro IA nace como una propuesta que busca aprovechar la cámara, los sensores y la capacidad de procesamiento de un celular para reconocer situaciones del entorno y comunicar esta información mediante voz.

## Objetivos

### Objetivo general

Desarrollar un prototipo de asistencia basado en inteligencia artificial capaz de reconocer posibles peligros peatonales mediante la cámara de un celular, proporcionando alertas auditivas sin depender de una conexión permanente a internet.

### Objetivos específicos

- Construir un dataset de imágenes del entorno peatonal.
- Desarrollar redes neuronales convolucionales desde cero.
- Evaluar diferentes arquitecturas y configuraciones de entrenamiento.
- Mejorar la clasificación mediante Ensemble Learning.
- Implementar los modelos en una aplicación móvil mediante TensorFlow.js.
- Incorporar alertas por voz.
- Utilizar los sensores del celular para asistir en el posicionamiento de la cámara.
- Permitir el funcionamiento local mediante tecnología PWA.

---

## Funcionalidades

- Reconocimiento de seis categorías del entorno.
- Clasificación en tiempo real.
- Alertas auditivas automáticas.
- Procesamiento local de imágenes.
- Funcionamiento offline después de la carga inicial.
- Ensemble de cinco redes neuronales.
- Visualización de probabilidades de clasificación.
- Confirmación temporal de predicciones.
- Estado de incertidumbre.
- Asistencia para orientar correctamente la cámara.
- Estimación geométrica del inicio del suelo visible.
- Interfaz con botones grandes y controles sencillos.
- Instalación como aplicación móvil mediante PWA.

### Categorías de clasificación

| Clase | Descripción |
|---|---|
| `calle` | Calle o zona de circulación vehicular |
| `desnivel` | Cambio de altura en el suelo |
| `escalera_baja` | Escaleras hacia abajo |
| `escalera_sube` | Escaleras hacia arriba |
| `libre` | Sin peligro detectado |
| `obstaculo` | Posible obstáculo en el camino |

---

## Demostración

La aplicación fue probada en un iPhone 13 durante un recorrido por las instalaciones universitarias, incluyendo espacios interiores y exteriores.

### Interfaz de la aplicación

<p align="center">
    <img src="docs/images/inicio.png" width="28%" alt="Pantalla de inicio">
    <img src="docs/images/incertidumbre.png" width="28%" alt="Estado de incertidumbre">
    <img src="docs/images/libre.png" width="28%" alt="Sin peligro detectado">
</p>

### Reconocimiento de peligros

| Calle | Desnivel | Obstáculo |
|:---:|:---:|:---:|
| ![Calle](docs/images/calle.png) | ![Desnivel](docs/images/desnivel.png) | ![Obstáculo](docs/images/obstaculo.png) |

| Escalera hacia arriba | Escalera hacia abajo |
|:---:|:---:|
| <img src="docs/images/escalera_sube.png" width="220"> | <img src="docs/images/escalera_baja.png" width="220"> |

Las imágenes corresponden a capturas reales de la demostración del proyecto.

La demostración permite observar el funcionamiento de la aplicación, pero no constituye una evaluación estadística independiente.

---

## Arquitectura del sistema

El sistema se divide en cuatro componentes principales:

1. Captura y preparación de imágenes.
2. Clasificación mediante redes neuronales.
3. Procesamiento y confirmación de predicciones.
4. Comunicación de resultados mediante voz e interfaz visual.

```mermaid
flowchart TD
    A[Camara del celular] --> B[Captura de fotograma]
    B --> C[Preprocesamiento de imagen]
    C --> D[Imagen 128 x 128 RGB]

    D --> M1[CNN 1]
    D --> M2[CNN 2]
    D --> M3[CNN 3]
    D --> M4[CNN 4]
    D --> M5[CNN 5]

    M1 --> E[Ensemble Learning]
    M2 --> E
    M3 --> E
    M4 --> E
    M5 --> E

    E --> F[Promedio de probabilidades]
    F --> G[Suavizado temporal]
    G --> H[Confirmacion de prediccion]
    H --> I[Decision]

    I --> J[Alerta por voz]
    I --> K[Interfaz visual]

    L[Sensor de orientacion] --> N[Asistencia de posicionamiento]
    N --> J

    O[Service Worker] --> P[Cache local]
    P --> D
```

### Flujo de funcionamiento

```mermaid
sequenceDiagram
    actor Usuario
    participant App
    participant Camara
    participant CNN
    participant Voz

    Usuario->>App: Iniciar reconocimiento
    App->>Camara: Solicitar acceso
    Camara-->>App: Fotogramas

    loop Reconocimiento continuo
        App->>App: Preprocesar imagen
        App->>CNN: Enviar imagen
        CNN-->>App: Probabilidades
        App->>App: Promediar predicciones
        App->>App: Confirmar categoria

        alt Peligro detectado
            App->>Voz: Generar alerta
            Voz-->>Usuario: Advertencia auditiva
        else Confianza insuficiente
            App->>App: Estado de incertidumbre
        else Sin peligro detectado
            App-->>Usuario: Actualizar estado
        end
    end
```

---

## Dataset

Para el entrenamiento se utilizaron fotografías y videos propios, imágenes recuperadas de la primera versión del proyecto e imágenes provenientes de Wikimedia Commons.

Inicialmente se contó con 5055 imágenes. Posteriormente se realizaron diferentes procesos de limpieza, clasificación y ampliación del dataset.

### Evolución del dataset

```mermaid
flowchart TD
    A[5055 imagenes originales] --> B[Deteccion de duplicados]
    B --> C[Revision de calidad]
    C --> D[Clasificacion manual]

    E[Imagenes de Wikimedia Commons] --> F[Revision visual]
    G[Nuevas fotografias propias] --> H[Etiquetado manual]

    D --> I[Dataset consolidado]
    F --> I
    H --> I

    I --> J[3053 imagenes]

    K[Videos del campus] --> L[Extraccion de fotogramas]
    L --> M[Separacion por clips]

    J --> N[Entrenamiento especializado]
    M --> N

    M --> O[Evaluacion con clips retenidos]

    N --> P[3115 imagenes de entrenamiento]
    O --> Q[196 imagenes de evaluacion]

    J --> R[Entrenamiento final]
    L --> R
    S[Imagenes externas adicionales] --> R

    R --> T[3321 imagenes]
```

### Distribución inicial

| Categoría | Cantidad |
|---|---:|
| Calle | 377 |
| Desnivel | 1078 |
| Escalera hacia abajo | 603 |
| Escalera hacia arriba | 533 |
| Camino libre | 1461 |
| Obstáculo | 1003 |
| **Total** | **5055** |

### Dataset consolidado

| Categoría | Entrenamiento | Validación | Validación nueva | Prueba |
|---|---:|---:|---:|---:|
| Calle | 146 | 26 | 2 | 41 |
| Desnivel | 398 | 130 | 27 | 146 |
| Escalera hacia abajo | 181 | 58 | 11 | 74 |
| Escalera hacia arriba | 141 | 49 | 8 | 65 |
| Camino libre | 494 | 189 | 35 | 204 |
| Obstáculo | 344 | 119 | 30 | 135 |
| **Total** | **1704** | **571** | **113** | **665** |

### Especialización al entorno universitario

Se obtuvieron 254 fotogramas provenientes de 69 clips, utilizando Python y OpenCV para extraer imágenes cada 0,5 segundos.

La separación de entrenamiento y evaluación se realizó por clips, evitando utilizar fotogramas de un mismo video en ambos conjuntos.

| Categoría | Entrenamiento V2 | Evaluación V2 | Entrenamiento final |
|---|---:|---:|---:|
| Calle | 215 | 8 | 223 |
| Desnivel | 701 | 42 | 743 |
| Escalera hacia abajo | 371 | 26 | 400 |
| Escalera hacia arriba | 278 | 15 | 300 |
| Camino libre | 922 | 66 | 988 |
| Obstáculo | 628 | 39 | 667 |
| **Total** | **3115** | **196** | **3321** |

### Ejemplos del dataset

<p align="center">
    <img src="docs/images/clases.jpg" width="850" alt="Ejemplos de las seis categorias">
</p>

---

## Preparación de los datos

Antes de realizar el entrenamiento se aplicaron diferentes técnicas para preparar las imágenes.

### Preprocesamiento

- Detección y eliminación de duplicados.
- Revisión del brillo y la nitidez.
- Revisión manual de etiquetas.
- Eliminación de imágenes poco representativas.
- Redimensionamiento a 128 × 128 píxeles.
- Conversión a RGB.
- Conservación de proporciones mediante letterbox.
- Normalización de valores entre 0 y 1.

```mermaid
flowchart LR
    A[Imagen original] --> B[Revision]
    B --> C[Letterbox]
    C --> D[128 x 128 RGB]
    D --> E[Normalizacion]
    E --> F[Tensor de entrada]
    F --> G[CNN]
```

La normalización se realiza mediante:

$$
x_{normalizado} = \frac{x}{255}
$$

### Data Augmentation

Durante el entrenamiento se aplicaron modificaciones aleatorias sobre las imágenes para generar variaciones de los ejemplos originales.

| Técnica | Configuración |
|---|---|
| Horizontal Flip | Aleatorio |
| Rotation | ±2,5 % de una vuelta |
| Zoom | ±8 % |
| Contrast | 20 % |
| Brightness | 12 % |
| Translation | Desplazamiento aleatorio |
| Gaussian Noise | 0,015 |
| Mixup | 50 % de los lotes |
| Balanced Sampling | Activado |

### Mixup

Mixup permite combinar dos imágenes y sus respectivas etiquetas para generar nuevos ejemplos durante el entrenamiento.

$$
\tilde{x} = \lambda x_i + (1-\lambda)x_j
$$

$$
\tilde{y} = \lambda y_i + (1-\lambda)y_j
$$

Esta técnica busca reducir la dependencia del modelo de ejemplos específicos y mejorar su capacidad de generalización.

---

## Arquitectura neuronal

El modelo utiliza una red neuronal convolucional residual desarrollada desde cero mediante TensorFlow y Keras.

No se utilizaron modelos preentrenados ni técnicas de Transfer Learning.

### Arquitectura general

```mermaid
flowchart TD
    A[Input 128 x 128 x 3] --> B[Conv 5x5]
    B --> C[Batch Normalization]
    C --> D[ReLU]
    D --> E[Max Pooling]

    E --> F[Residual Block 1]
    F --> G[Residual Block 2]
    G --> H[Residual Block 3]
    H --> I[Residual Block 4]

    I --> J[Average Pooling]
    J --> K[Flatten 384]
    K --> L[Dense 64]
    L --> M[Batch Normalization]
    M --> N[ReLU]
    N --> O[Dropout 0.35]
    O --> P[Dense 6]
    P --> Q[Softmax]
    Q --> R[Probabilidades de clasificacion]
```

### Dimensiones de la arquitectura

| Capa o bloque | Dimensiones de salida |
|---|---|
| Input | 128 × 128 × 3 |
| Stem convolucional | 32 × 32 × 16 |
| Residual Block 1 | 32 × 32 × 16 |
| Residual Block 2 | 16 × 16 × 32 |
| Residual Block 3 | 8 × 8 × 64 |
| Residual Block 4 | 8 × 8 × 96 |
| Average Pooling | 2 × 2 × 96 |
| Flatten | 384 |
| Dense | 64 |
| Dropout | 64 |
| Output Softmax | 6 |

### Parámetros

| Tipo | Cantidad |
|---|---:|
| Parámetros totales | 249590 |
| Parámetros entrenables | 248214 |
| Parámetros no entrenables | 1376 |

### Bloque residual

Las conexiones residuales permiten sumar la entrada de un bloque a su salida, facilitando el aprendizaje de la red.

```mermaid
flowchart TD
    A[Entrada] --> B[Convolucion]
    B --> C[Batch Normalization]
    C --> D[ReLU]
    D --> E[Convolucion]
    E --> F[Batch Normalization]

    A --> G[Conexion residual]
    G --> H[Suma]
    F --> H

    H --> I[ReLU]
    I --> J[Salida]
```

Matemáticamente:

$$
y = F(x) + x
$$

Cuando las dimensiones no coinciden, se utiliza una proyección para realizar la suma.

### Funciones de activación

#### ReLU

$$
ReLU(x) = \max(0,x)
$$

#### Softmax

$$
P_i = \frac{e^{z_i}}{\sum_{j=1}^{6}e^{z_j}}
$$

Softmax permite obtener una distribución de probabilidades entre las seis categorías.

---

## Entrenamiento

Durante el desarrollo se probaron distintas arquitecturas, cantidades de parámetros, configuraciones de entrenamiento y técnicas de regularización.

### Búsqueda de hiperparámetros

Se utilizó Random Search para evaluar 12 configuraciones diferentes. Las tres configuraciones con mejores resultados fueron evaluadas mediante validación cruzada de tres grupos.

```mermaid
flowchart TD
    A[Espacio de hiperparametros] --> B[Random Search]
    B --> C[12 configuraciones]
    C --> D[Entrenamiento inicial]
    D --> E[Evaluacion]
    E --> F[Seleccion de las 3 mejores]
    F --> G[Cross Validation]
    G --> H[Configuracion seleccionada]
    H --> I[Entrenamientos posteriores]
```

### Configuración final

| Hiperparámetro | Valor |
|---|---|
| Optimizador | AdamW |
| Loss Function | Categorical Crossentropy |
| Learning Rate | 0,0005 |
| Weight Decay | 0,0001 |
| Regularización L2 | 0,00005 |
| Batch Size | 24 |
| Épocas | 40 |
| Dropout | 35 % |
| Batch Normalization Momentum | 0,9 |
| Inicialización | He Normal |
| Número de modelos | 5 |
| Hardware | CPU |
| Transfer Learning | No |

### Función de costo

Se utilizó Categorical Crossentropy para calcular el error entre las probabilidades predichas y las categorías esperadas.

$$
L = -\sum_{i=1}^{6} y_i \log(\hat{y}_i)
$$

### Proceso de aprendizaje

```mermaid
flowchart TD
    A[Batch de imagenes] --> B[Forward Propagation]
    B --> C[Predicciones]
    C --> D[Calculo de la funcion de costo]
    D --> E[Backpropagation]
    E --> F[Calculo de gradientes]
    F --> G[Actualizacion mediante AdamW]
    G --> H{Entrenamiento terminado?}

    H -->|No| A
    H -->|Si| I[Guardar modelo]
```

---

## Ensemble Learning

En lugar de utilizar una única red neuronal, CaminoSeguro IA combina cinco CNN con la misma arquitectura, entrenadas con diferentes semillas aleatorias.

Cada modelo genera seis probabilidades. Posteriormente se calcula el promedio de las predicciones de los cinco modelos.

```mermaid
flowchart LR
    A[Imagen] --> B[CNN 1]
    A --> C[CNN 2]
    A --> D[CNN 3]
    A --> E[CNN 4]
    A --> F[CNN 5]

    B --> G[Promedio]
    C --> G
    D --> G
    E --> G
    F --> G

    G --> H[Probabilidades finales]
    H --> I[Categoria seleccionada]
```

La predicción final se obtiene mediante:

$$
P_{ensemble}(c) = \frac{1}{5}\sum_{i=1}^{5}P_i(c)
$$

El objetivo es reducir la dependencia de las decisiones de una única red neuronal.

### Comparación

| Método | Balanced Accuracy |
|---|---:|
| Promedio de modelos individuales | 62,3 % |
| Ensemble de cinco CNN | **74,3 %** |

---

## Resultados

La evaluación del modelo especializado se realizó utilizando 196 fotogramas correspondientes a 44 clips del entorno universitario.

### Resultados generales

| Métrica | Resultado |
|---|---:|
| Balanced Accuracy | **74,27 %** |
| Accuracy | 67,86 % |
| F1 Score Macro | 70,72 % |
| Accuracy por clip | 70,45 % |
| Intervalo de confianza del 95 % | 59,3–83,3 % |
| Peligro clasificado como libre | 1,64 % |
| Libre clasificado como peligro | 37,9 % |
| Recall de alerta agregada | 88,5 % |
| AUC peligro frente a libre | 0,859 |
| Fotogramas de evaluación | 196 |
| Clips de evaluación | 44 |

Balanced Accuracy fue seleccionada como métrica principal debido a que las categorías no contaban con la misma cantidad de ejemplos.

$$
BalancedAccuracy = \frac{1}{6}\sum_{i=1}^{6}Recall_i
$$

### Comparación de experimentos

| Configuración | Balanced Accuracy |
|---|---:|
| Modelo base | 55,1 % |
| Modelo sin imágenes externas | 59,4 % |
| Modelo con escaleras adicionales | 57,7 % |
| Ensemble especializado V2 | **74,3 %** |

<p align="center">
    <img src="docs/images/campus.png" width="750" alt="Comparacion de resultados">
</p>

### Resultados por categoría

| Categoría | Precision | Recall | F1 Score | Soporte |
|---|---:|---:|---:|---:|
| Calle | 87,5 % | 87,5 % | 87,5 % | 8 |
| Desnivel | 67,4 % | 69,0 % | 68,2 % | 42 |
| Escalera hacia abajo | 41,5 % | 65,4 % | 50,7 % | 26 |
| Escalera hacia arriba | 68,2 % | 100 % | 81,1 % | 15 |
| Camino libre | 95,3 % | 62,1 % | 75,2 % | 66 |
| Obstáculo | 61,5 % | 61,5 % | 61,5 % | 39 |

### Matriz de confusión

<p align="center">
    <img src="docs/images/matriz_confusion.png" width="750" alt="Matriz de confusion">
</p>

Uno de los resultados más importantes fue que solamente 2 de los 122 fotogramas correspondientes a situaciones de peligro fueron clasificados como camino libre.

Sin embargo, este resultado no representa la tasa de fallos de las alertas por voz ni garantiza la seguridad del usuario.

### Modelo final

Después de evaluar la configuración seleccionada, se realizó un nuevo entrenamiento utilizando las 3321 imágenes disponibles para generar los modelos incorporados a la aplicación.

Los resultados del 74,27 % corresponden a la configuración evaluada con clips retenidos. El modelo desplegado requiere una nueva evaluación independiente.

---

## Grad-CAM

Para complementar las métricas de clasificación se utilizó Grad-CAM (Gradient-weighted Class Activation Mapping).

Esta técnica permite generar mapas de calor que muestran las regiones de una imagen relacionadas con la activación de una categoría en una red neuronal convolucional.

```mermaid
flowchart LR
    A[Imagen] --> B[CNN]
    B --> C[Mapas de activacion]
    B --> D[Gradientes]
    C --> E[Grad-CAM]
    D --> E
    E --> F[Mapa de calor]
    F --> G[Interpretacion visual]
```

<p align="center">
    <img src="docs/images/gradcam.jpg" width="850" alt="Mapas de calor Grad-CAM">
</p>

Los mapas corresponden a modelos de etapas anteriores de experimentación y permitieron analizar el comportamiento de las redes neuronales.

---

## Sistema de alertas

Para evitar cambios constantes entre las categorías detectadas, se implementaron técnicas de suavizado y confirmación temporal.

| Parámetro | Valor |
|---|---|
| Confianza mínima | 0,60 |
| Confirmaciones consecutivas | 3 |
| Suavizado exponencial | 0,45 |
| Intervalo de repetición de voz | 3500 ms |
| Umbral de peligro agregado | 0,60 |

El sistema también analiza la suma de las probabilidades correspondientes a obstáculos, desniveles y escaleras.

```mermaid
flowchart TD
    A[Probabilidades del ensemble] --> B[Suavizado temporal]
    B --> C{Peligro agregado?}

    C -->|Si| D[Confirmar peligro]
    D --> E[Alerta de precaucion]

    C -->|No| F{Confianza suficiente?}

    F -->|No| G[Estado de incertidumbre]
    F -->|Si| H[Confirmar categoria]

    H --> I{Categoria detectada}
    I --> J[Alerta especifica]
    I --> K[Sin peligro detectado]

    E --> L[Sintesis de voz]
    J --> L
```

---

## Sensores y geometría

Además del reconocimiento de imágenes, la aplicación utiliza los sensores de orientación del celular.

El usuario recibe instrucciones por voz para mantener el dispositivo en una posición adecuada, aproximadamente a la altura del pecho.

### Calibración de orientación

```mermaid
flowchart TD
    A[Iniciar aplicacion] --> B[Solicitar permisos]
    B --> C{Sensor disponible?}

    C -->|No| D[Continuar sin asistencia]
    C -->|Si| E[Leer inclinacion]

    E --> F{Posicion adecuada?}
    F -->|No| G[Indicar ajuste por voz]
    G --> E

    F -->|Si| H[Guardar referencia]
    H --> I[Iniciar reconocimiento]

    I --> J{Orientacion incorrecta?}
    J -->|No| I
    J -->|Si| K[Solicitar correccion]
    K --> I
```

### Estimación del suelo visible

Se utilizaron principios básicos de trigonometría para estimar desde qué distancia comienza a verse el suelo.

$$
\theta = 90^\circ - \beta + \frac{FOV_v}{2}
$$

$$
d = \frac{h}{\tan(\theta)}
$$

Donde:

- $h$: altura del celular respecto al suelo.
- $\beta$: inclinación del dispositivo.
- $FOV_v$: campo de visión vertical supuesto.
- $\theta$: ángulo del límite inferior de visión.
- $d$: distancia horizontal al inicio del suelo visible.

### Configuración inicial

| Parámetro | Valor |
|---|---|
| Altura del celular | 1,50 m |
| Campo de visión vertical supuesto | 55° |

<p align="center">
    <img src="docs/images/geometria.png" width="650" alt="Calculo geometrico">
</p>

> [!NOTE]
> Este cálculo estima el inicio del suelo visible suponiendo una superficie plana. No representa una medición directa de la distancia a los obstáculos ni ha sido calibrado mediante mediciones físicas.

---

## Funcionamiento offline

CaminoSeguro IA fue desarrollado como una Progressive Web App (PWA).

Los modelos fueron convertidos desde TensorFlow y Keras a un formato compatible con TensorFlow.js, permitiendo realizar las predicciones directamente desde el navegador.

Los cinco modelos ocupan aproximadamente 5,2 MB en total.

### Service Worker

El Service Worker permite almacenar los recursos necesarios para ejecutar la aplicación localmente.

Entre ellos:

- HTML, CSS y JavaScript.
- TensorFlow.js.
- Iconos.
- Web App Manifest.
- Archivos JSON de los modelos.
- Archivos binarios de los pesos.
- Categorías de clasificación.

```mermaid
flowchart TD
    A[Primera visita con internet] --> B[Service Worker]
    B --> C[Descargar interfaz]
    B --> D[Descargar TensorFlow.js]
    B --> E[Descargar cinco modelos]

    C --> F[Cache local]
    D --> F
    E --> F

    F --> G[Aplicacion instalada]
    G --> H[Camara del dispositivo]
    H --> I[Inferencia local]
    I --> J[Alertas por voz]
```

Una vez almacenados los recursos, la aplicación está diseñada para funcionar sin una conexión permanente a internet.

La disponibilidad de las voces del sistema puede variar según el dispositivo. La validación integral en modo avión todavía requiere pruebas documentadas en distintos celulares.

---

## Tecnologías utilizadas

### Inteligencia artificial

| Tecnología | Uso |
|---|---|
| Python | Desarrollo y entrenamiento |
| TensorFlow | Redes neuronales |
| Keras | Construcción de arquitecturas |
| TensorFlow.js | Inferencia en navegador |
| NumPy | Operaciones matriciales |
| Scikit-learn | Evaluación y métricas |
| OpenCV | Procesamiento de imágenes |

### Desarrollo de aplicaciones

| Tecnología | Uso |
|---|---|
| HTML5 | Estructura |
| CSS3 | Diseño visual |
| JavaScript | Lógica de la aplicación |
| MediaDevices API | Acceso a la cámara |
| Web Speech API | Alertas por voz |
| DeviceOrientation API | Sensores |
| Service Worker | Almacenamiento offline |
| Web App Manifest | Instalación PWA |

### Herramientas adicionales

- PySide6.
- Jupyter Notebook.
- Pandas.
- Matplotlib.
- Seaborn.
- Cloudflare Tunnel.
- Git y GitHub.

---

## Estructura del proyecto

La estructura esperada del proyecto original es la siguiente:

```text
CaminoSeguro_V2/
│
├── app/
│   ├── index.html
│   ├── manifest.json
│   ├── sw.js
│   ├── icon-192.png
│   ├── icon-512.png
│   │
│   ├── libs/
│   │   └── tf.min.js
│   │
│   └── modelo_web/
│       └── campus/
│           ├── classes.json
│           ├── k_s1/
│           │   ├── model.json
│           │   └── group1-shard1of1.bin
│           ├── k_s2/
│           ├── k_s3/
│           ├── k_s4/
│           └── k_s5/
│
├── training/
│   ├── cs_lib.py
│   ├── exp15_entrenar.py
│   ├── eval_videos.py
│   ├── exportar_campus.py
│   └── verificar_campus.js
│
├── models/
│   └── experimento_15/
│
├── results/
│   ├── auditoria/
│   └── articulo/
│
├── dataset_experimento_11/
│
├── docs/
│   └── images/
│
├── 01_preparacion_datos.ipynb
├── 02_entrenamiento_resultados.ipynb
└── README.md
```

Los modelos y sus respectivos archivos de pesos deben conservar las rutas utilizadas por la aplicación.

---

## Evolución del proyecto

```mermaid
flowchart TD
    A[CaminoSeguro IA V1] --> B[Teachable Machine]
    B --> C[Prototipo inicial]

    C --> D[CaminoSeguro IA V2]
    D --> E[Dataset propio]
    E --> F[CNN desde cero]
    F --> G[Experimentacion]
    G --> H[Arquitectura residual]
    H --> I[Especializacion al campus]
    I --> J[Ensemble de cinco CNN]
    J --> K[TensorFlow.js]
    K --> L[Aplicacion PWA]
    L --> M[Sensores y alertas por voz]
    M --> N[Demostracion en iPhone]
```

### Primera versión

- Modelo generado mediante Teachable Machine.
- Primer dataset de imágenes.
- Reconocimiento básico del entorno.
- Aplicación de escritorio y versión web.

### Segunda versión

- Redes neuronales entrenadas desde cero.
- Arquitectura residual propia.
- Limpieza y ampliación del dataset.
- Random Search y validación cruzada.
- Ensemble Learning.
- Especialización al entorno universitario.
- Inferencia local mediante TensorFlow.js.
- Sensores de orientación.
- Geometría aplicada al campo de visión.
- Aplicación instalable mediante PWA.

---

## Limitaciones

- El modelo está especializado en el entorno universitario.
- Todavía existen confusiones entre algunas categorías.
- La clasificación no identifica la ubicación exacta de los obstáculos.
- No proporciona indicaciones fiables de izquierda y derecha.
- La estimación geométrica no representa la distancia real a los obstáculos.
- Se requieren más evaluaciones en recorridos independientes.
- Todavía no se han realizado pruebas experimentales con personas con discapacidad visual.
- Se requiere evaluar la latencia, el consumo de batería y la compatibilidad con diferentes dispositivos.

---

## Trabajo futuro

- Ampliar el conjunto de datos.
- Incorporar nuevos entornos de entrenamiento.
- Implementar detección de objetos.
- Incorporar segmentación semántica.
- Investigar técnicas de estimación de profundidad.
- Mejorar la clasificación de peligros.
- Implementar asistencia direccional.
- Optimizar el rendimiento de los modelos.
- Realizar pruebas en diferentes dispositivos.
- Evaluar la accesibilidad mediante protocolos apropiados.
- Desarrollar una aplicación móvil nativa.

---

## Documentación científica

El desarrollo del proyecto se encuentra documentado mediante notebooks, resultados experimentales, matrices de confusión, gráficas, evidencias y un artículo científico.

**Título del artículo:**

*CaminoSeguro IA: detección de peligros peatonales mediante redes neuronales en entornos universitarios.*

### Notebooks

| Archivo | Contenido |
|---|---|
| `01_preparacion_datos.ipynb` | Preparación, limpieza y organización del dataset |
| `02_entrenamiento_resultados.ipynb` | Entrenamiento, experimentación y evaluación |

### Referencias

- LeCun et al. (1998). Gradient-based learning applied to document recognition. [DOI](https://doi.org/10.1109/5.726791).
- He et al. (2016). Deep Residual Learning for Image Recognition. [DOI](https://doi.org/10.1109/CVPR.2016.90).
- Ioffe y Szegedy (2015). Batch Normalization. [Artículo](https://proceedings.mlr.press/v37/ioffe15.html).
- Bergstra y Bengio (2012). Random Search for Hyper-Parameter Optimization. [Artículo](https://www.jmlr.org/papers/v13/bergstra12a.html).
- Srivastava et al. (2014). Dropout. [Artículo](https://jmlr.org/papers/v15/srivastava14a.html).
- Loshchilov y Hutter (2019). Decoupled Weight Decay Regularization. [Artículo](https://arxiv.org/abs/1711.05101).
- Zhang et al. (2018). Mixup: Beyond Empirical Risk Minimization. [Artículo](https://arxiv.org/abs/1710.09412).
- Selvaraju et al. (2017). Grad-CAM. [DOI](https://doi.org/10.1109/ICCV.2017.74).
- Smilkov et al. (2019). TensorFlow.js: Machine Learning for the Web and Beyond. [Artículo](https://research.google/pubs/tensorflowjs-machine-learning-for-the-web-and-beyond/).
- Kuriakose et al. (2023). DeepNAVI. [DOI](https://doi.org/10.1016/j.eswa.2022.118720).

---

## Instalación y ejecución

### 1. Requisitos

Para ejecutar la aplicación no es necesario volver a entrenar las redes neuronales.

Se requiere:

- Python 3.
- Navegador moderno.
- Cámara disponible.
- Los cinco modelos TensorFlow.js.
- Los archivos originales de la aplicación.
- Conexión a internet durante la primera instalación.

Para utilizar la cámara desde un celular se requiere una conexión HTTPS.

### 2. Descargar el repositorio

Desde GitHub, seleccionar:

**Code > Download ZIP**

También se puede clonar el repositorio utilizando su URL mediante Git:

```bash
git clone URL_DEL_REPOSITORIO
```

Ingresar a la carpeta descargada.

### 3. Ejecutar en computadora

Abrir una terminal desde la carpeta raíz del proyecto.

Ejecutar:

```bash
python -m http.server 8000 --directory app
```

En Windows también se puede utilizar:

```bash
py -m http.server 8000 --directory app
```

Abrir en el navegador:

```text
http://localhost:8000
```

Presionar **COMENZAR** y permitir el acceso a la cámara.

### 4. Ejecutar en el celular mediante Cloudflare

Descargar e instalar Cloudflare Tunnel:

https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/

Mantener abierta la terminal del servidor Python.

Abrir una segunda terminal y ejecutar:

```bash
cloudflared tunnel --url http://localhost:8000
```

Cloudflare generará una dirección HTTPS similar a:

```text
https://ejemplo.trycloudflare.com
```

Abrir la dirección generada desde el navegador del celular.

Aceptar los permisos de cámara y sensores.

> [!IMPORTANT]
> La dirección generada por Cloudflare corresponde a un túnel temporal público. No se deben exponer archivos privados o datos personales.

### 5. Instalación en iPhone

1. Abrir la dirección HTTPS desde Safari.
2. Esperar a que carguen los modelos.
3. Presionar el botón Compartir.
4. Seleccionar Añadir a pantalla de inicio.
5. Confirmar la instalación.
6. Abrir CaminoSeguro IA desde su nuevo icono.
7. Permitir el acceso a la cámara y los sensores.

### 6. Instalación en Android

1. Abrir la dirección HTTPS desde Chrome.
2. Esperar a que carguen los modelos.
3. Abrir el menú del navegador.
4. Seleccionar Instalar aplicación o Añadir a pantalla de inicio.
5. Confirmar la instalación.
6. Abrir la aplicación y aceptar los permisos.

### 7. Preparar el funcionamiento offline

1. Abrir la aplicación con conexión a internet.
2. Esperar a que se descarguen los cinco modelos.
3. Verificar el indicador de almacenamiento offline.
4. Instalar la aplicación.
5. Cerrar y volver a abrir CaminoSeguro IA.
6. Activar el modo avión y comprobar su funcionamiento en un entorno controlado.

### 8. Entrenar las redes neuronales (opcional)

Para reproducir los experimentos es necesario contar con los datasets, scripts y metadatos originales.

Crear un entorno virtual:

```bash
python -m venv .venv
```

Activarlo en Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

En Linux o macOS:

```bash
source .venv/bin/activate
```

Actualizar pip:

```bash
python -m pip install --upgrade pip
```

Instalar las dependencias:

```bash
pip install tensorflow numpy pandas scikit-learn scipy pillow opencv-python matplotlib seaborn pyside6 jupyter
```

Esta lista corresponde a las dependencias principales. Para reproducir exactamente el entorno original también se deben conservar las versiones utilizadas durante el desarrollo.

### 9. Entrenamiento del ensemble final

Desde PowerShell, en la carpeta raíz del proyecto:

```powershell
$env:TRAIN_SPLITS = 'train,validation,validation_nueva,test'
$env:EXTRA = 'extra_todo'
$env:EPOCAS = '40'

Remove-Item Env:SIN_EXTERNAL -ErrorAction SilentlyContinue

1..5 | ForEach-Object {
    $env:TAG = "k_s$_"
    $env:SEED = "$( $_ * 17 )"

    python training/exp15_entrenar.py

    if ($LASTEXITCODE -ne 0) {
        throw 'Error de entrenamiento'
    }
}
```

Este proceso entrena las cinco redes neuronales con diferentes semillas aleatorias.

Se requieren los metadatos y archivos originales del dataset, incluyendo `results/auditoria/grupos.csv` y `extra_todo.csv`.

Este procedimiento corresponde al entrenamiento de los modelos desplegados, no a la evaluación con clips retenidos.

### 10. Exportar los modelos

Convertir los modelos al formato TensorFlow.js:

```bash
python training/exportar_campus.py
```

Verificar la conversión mediante Node.js:

```bash
node training/verificar_campus.js
```

La exportación requiere los modelos entrenados y los archivos auxiliares originales.

### 11. Ejecutar los notebooks

```bash
jupyter notebook
```

Abrir:

```text
01_preparacion_datos.ipynb
02_entrenamiento_resultados.ipynb
```

---

## Solución de problemas

| Problema | Solución |
|---|---|
| La cámara no abre | Verificar HTTPS y permisos |
| Los modelos no cargan | Revisar las rutas de los archivos JSON y BIN |
| La aplicación no funciona offline | Comprobar la instalación del Service Worker y la caché |
| No se escucha la voz | Revisar el volumen y las voces disponibles |
| No funcionan los sensores | Revisar los permisos de orientación |
| No reconoce Python | Utilizar `py` o revisar la instalación |
| No funciona Cloudflare | Verificar que el servidor Python esté ejecutándose |
| Aparece una versión anterior | Revisar la caché y la versión del Service Worker |

Para detener el servidor o Cloudflare, presionar:

```text
Ctrl + C
```

---

## Licencia

La licencia del código fuente y de los modelos está pendiente de definición.

Las imágenes provenientes de fuentes externas conservan sus respectivas licencias y condiciones de uso.

---

## Autora

**Ana Cabrera Gutiérrez**

Estudiante de Ingeniería en Inteligencia Artificial.

Universidad Católica Boliviana «San Pablo».

Santa Cruz de la Sierra, Bolivia.

- Correo académico: ana.cabrera@ucb.edu.bo
- ORCID: https://orcid.org/0009-0002-9565-4578

---

<p align="center">
    <strong>CaminoSeguro IA V2</strong>
    <br>
    Inteligencia artificial al servicio de la accesibilidad.
    <br><br>
    Desarrollado en Bolivia, 2026.
</p>
