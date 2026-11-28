# Guion y preguntas · CaminoSeguro IA V2

Guion de 5 minutos: las 15 diapositivas son breves. Prioriza las ideas centrales; el video puede seguir en paralelo.

## 01. CaminoSeguro IA V2 (15 s)
Presenta el propósito y explica que el modelo clasifica escenas completas, no localiza objetos. Es un complemento de asistencia, no una garantía de seguridad.

## 02. ¿Cómo funciona? (15 s)
Explica el flujo. CNN significa red neuronal convolucional. La inferencia es usar una red ya entrenada para producir una predicción.

## 03. De las fotografías al dataset (20 s)
El dataset original venía de Teachable Machine, pero no se reutilizaron sus pesos. Se revisaron las imágenes y se añadieron ejemplos del campus.

## 04. Preparar y separar las imágenes (20 s)
Letterbox evita deformar la imagen. Normalización transforma 0–255 a 0–1. Data leakage ocurre cuando la evaluación contiene información que el modelo ya vio. Los clips retenidos se usaron para comparar configuraciones.

## 05. Cómo una CNN ve una imagen (25 s)
La primera convolución es 5×5 con 16 filtros y stride 2. Después MaxPool reduce a 32×32. Residual 1 conserva tamaño; residual 2 y 3 reducen; residual 4 aumenta canales a 96. AveragePool produce 2×2×96, Flatten lo convierte en 384 números, Dense 64 combina y Dense 6 con Softmax clasifica.

## 06. El bloque residual (20 s)
No es una ResNet preentrenada. Es una arquitectura propia inspirada en conexiones residuales. ReLU aporta no linealidad; BN estabiliza activaciones. El atajo facilita el flujo del gradiente.

## 07. Cómo aprende una red (25 s)
Forward: cálculos desde entrada a salida. Crossentropy: −sum(y log p). Backprop usa regla de la cadena. AdamW usa estimaciones de primer y segundo momento del gradiente y weight decay separado. Entrenamiento CPU, sin transfer learning.

## 08. Aprender patrones, no memorizar (20 s)
Overfitting significa aprender demasiado los ejemplos de entrenamiento y generalizar peor. Augmentation, Mixup, Dropout, L2 y weight decay son estrategias para reducirlo; balanced sampling atiende el desequilibrio. Dropout se desactiva durante inferencia.

## 09. Buscar y comparar configuraciones (15 s)
Random Search no explora toda la cuadrícula como Grid Search. Se probaron 12 configuraciones y top 3 en 3 folds. La ganadora de esa fase fue CNN base 58,44% BA media; la residual se mantuvo para los experimentos de campus, no afirmar que ganó Random Search.

## 10. Cinco redes, una decisión (20 s)
Cada CNN se entrenó desde cero con semilla distinta y misma arquitectura. Se promedian los seis vectores de probabilidades y se selecciona la clase con mayor promedio. El ejemplo interactivo solo ilustra una clase, no es inferencia real.

## 11. Resultados del modelo V2 (25 s)
Accuracy divide aciertos entre ejemplos. BA promedia recall por clase para evitar que las clases grandes dominen. F1 es media armónica de precisión y recall; macro promedia clases. El resultado corresponde a V2 retenido, no al reentrenamiento final.

## 12. Entender las predicciones (20 s)
La diagonal representa aciertos. Ejemplo: 17 de 26 escaleras abajo fueron clasificadas correctamente. Grad-CAM permite interpretar regiones relevantes, no demuestra causalidad ni seguridad. 2/122 peligros se predijeron libre, no es una métrica de fallos de voz.

## 13. De Python al celular (20 s)
Exportación: model.json describe arquitectura y bin contiene pesos. La verificación comparó 24 imágenes, coincidencia de clase 24/24 y diferencia máxima 3,58×10⁻⁷. Offline diseñado mediante caché; modo avión integral es una extensión de pruebas.

## 14. Alertas y orientación (20 s)
EMA es promedio móvil exponencial. La alerta agregada tiene confirmación propia de dos ciclos. DeviceOrientation usa beta, 90° es vertical. La fórmula estima el punto más cercano del suelo visible, no distancia a un obstáculo.

## 15. Validación y próximos pasos (20 s)
Las pruebas futuras se proponen para ampliar el alcance. No se documentó una suite automatizada ni mediciones de batería o latencia; requieren instrumentación y dispositivos. La evaluación de usuarios requiere protocolo ético. Cierra con el logro de integrar IA, aplicación y sensores.

## Preguntas frecuentes del docente

**¿Por qué CNN y no una red densa?**

Las convoluciones reutilizan filtros y conservan patrones espaciales; una densa sobre píxeles tendría muchos pesos y no aprovecha directamente la estructura visual.

**¿Qué es un filtro y stride?**

Filtro: matriz aprendida que recorre la imagen. Stride: número de píxeles que avanza en cada paso.

**¿Por qué residual?**

El atajo facilita el flujo de información y gradientes. Si cambian dimensiones se aplica una proyección 1×1.

**¿Qué hace Flatten?**

Convierte los mapas 2×2×96 en un vector de 384 valores.

**¿Por qué Softmax?**

Convierte seis logits en probabilidades normalizadas para clasificación multiclase.

**¿Cómo aprende AdamW?**

Usa momentos del gradiente para adaptar actualizaciones y aplica weight decay separado. No es lo mismo que SGD con paso fijo.

**¿Por qué no transfer learning?**

El alcance académico exigía construir y entrenar la red desde cero.

**¿Qué es Mixup?**

Mezcla imágenes y etiquetas con el mismo coeficiente lambda; por eso las etiquetas pueden ser probabilidades blandas.

**¿Por qué Random Search en vez de Grid Search?**

Permite explorar combinaciones variadas con presupuesto de cómputo acotado. Grid Search recorre una cuadrícula completa.

**¿Ganó la residual en Random Search?**

No. La ganadora de esa fase fue una CNN base. La residual se mantuvo para experimentos especializados posteriores; no hay una justificación formal documentada de esa selección.

**¿Cómo evitaste fuga de datos?**

Separación por clips y revisión de duplicados. Esto reduce fuga temporal, aunque los lugares pueden coincidir y los clips se consultaron para comparar configuraciones.

**¿Por qué Balanced Accuracy?**

Promedia el recall de cada clase, independientemente de su cantidad de ejemplos.

**¿Qué es F1 macro?**

Media de los F1 de cada clase. F1 es 2PR/(P+R).

**¿El 74,3% es del modelo instalado?**

Es del ensemble V2 con clips retenidos. El modelo instalado se reentrenó con 3321 imágenes y requiere evaluación nueva.

**¿Qué significa 2/122?**

Dos fotogramas de peligro fueron clasificados libre. No mide los fallos de alerta por voz ni demuestra seguridad.

**¿Qué es bootstrap por clips?**

Remuestrear clips completos con reemplazo para estimar variabilidad; IC95% BA 59,3–83,3%.

**¿Por qué no detección de objetos?**

El alcance se centró en clasificación de escena con etiquetas por imagen; detección requiere ubicaciones anotadas y otra arquitectura.

**¿Por qué no izquierda/derecha?**

Se ensayaron recortes; el clasificador de imagen completa no se trasladó bien a ellos. Se necesitan etiquetas por región y evaluación específica.

**¿Qué estima la geometría?**

La distancia horizontal al inicio del suelo visible en superficie plana con FOV supuesto; no la distancia a un obstáculo.

**¿Qué pruebas unitarias o integración añadirías?**

Pruebas automatizadas para normalización, promedio, umbrales, sensores simulados, permisos y conexión entre captura e inferencia. No hay suite formal documentada.

**¿Qué pruebas de rendimiento añadirías?**

Latencia por fotograma, memoria, temperatura y batería con sesiones prolongadas. No hay mediciones documentadas; requieren instrumentación.

**¿Cómo verificar offline?**

Cargar y almacenar recursos, instalar, activar modo avión, reiniciar y probar cámara, inferencia y voz. La arquitectura lo permite, pero la prueba integral documentada está pendiente.

**¿Qué verifica la paridad Keras/TFJS?**

24/24 clases iguales, diferencia máxima 3,58e-7 para entradas de prueba. No sustituye una prueba integral del pipeline de cámara.

**¿Se probó con usuarios con discapacidad visual?**

No se documentaron pruebas con ese grupo. Sería una fase futura con consentimiento, supervisión y protocolo de seguridad.

