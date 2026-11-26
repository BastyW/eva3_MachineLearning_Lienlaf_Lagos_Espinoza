# Evaluación 3 · Deep Learning: diagnóstico de enfermedades en hojas (PlantVillage)

**Asignatura:** Machine Learning, Unidad 3 (INACAP)
**Equipo:** Bastián Lienlaf, Eliazar Lagos, Juan Espinoza

Prototipo para una empresa agrícola o vivero: a partir de la foto de una hoja, el
sistema indica el cultivo y si la hoja está sana o qué enfermedad presenta (38 clases).
Se comparan dos enfoques sobre el mismo conjunto de prueba:

1. **CNN propia** entrenada desde cero (4 bloques convolucionales, 1,2 M de parámetros, entrada 128×128).
2. **MobileNetV2 preentrenada en ImageNet** con transferencia de aprendizaje: una fase con el
   extractor congelado y otra de *fine-tuning* (entrada 224×224).

Además, el equipo revisa a mano una muestra de predicciones en **Label Studio**, la herramienta de
etiquetado de la Evaluación 2 (sección 7).

---

## 1. Estructura

```
├── 01_descargar_datos.py        descarga + extracción (misma fuente que TFDS)
├── 02_analisis_dataset.py       caracterización: volumen, clases, dimensiones, ejemplos
├── 03_particionar_datos.py      duplicados, partición 70/15/15 sin fuga, normalización, aumento
├── 04_entrenar_cnn.py           CNN propia desde cero
├── 05_entrenar_transfer.py      MobileNetV2: fase congelada + fine-tuning
├── 06_evaluar_modelos.py        evaluación final en prueba + comparación
├── run_all.ps1                  ejecuta los pasos 1 a 6 en orden
├── requirements.txt
├── src/
│   ├── config.py                rutas, semilla, hiperparámetros y criterios de éxito
│   ├── data.py                  Dataset, transformaciones y DataLoaders
│   ├── models.py                PlantCNN, MobileNetV2, congelar/descongelar, resumen de arquitectura
│   ├── engine.py                entrenamiento, evaluación, early stopping y checkpoints
│   ├── plots.py                 gráficos
│   └── utils.py                 semillas, registro de entorno y logs
├── revision_label_studio/       revisión manual: imágenes, clave.csv, export_equipo.csv, comparar.py
├── data/                        (se crea al descargar; no se incluye en el ZIP)
├── outputs/
│   ├── splits/                  train.csv, val.csv, test.csv, classes.json, norm_stats.json, limpieza_log.csv
│   ├── figures/                 todas las figuras del informe (01 … 11)
│   ├── metrics/                 historiales, métricas, matrices de confusión, comparación
│   ├── models/                  pesos del mejor checkpoint de cada modelo (.pt)
│   └── logs/                    salida completa de cada script + configuración/entorno en JSON
```

## 2. Entorno

Probado en Windows 11, Python 3.13, GPU NVIDIA RTX 4060 (8 GB), CUDA 12.8.
La GPU no es obligatoria, pero sin ella el entrenamiento tarda varias horas.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# PyTorch con CUDA (sin GPU, cambiar cu128 por cpu)
.\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

En Linux o macOS se usa `.venv/bin/python` en lugar de `.\.venv\Scripts\python.exe`.

## 3. Datos

* **Dataset:** PlantVillage (Hughes y Salathé, 2015), versión sin aumento publicada en
  Mendeley Data (https://data.mendeley.com/datasets/tywbtsjrjv/1). Es la misma URL que usa
  TensorFlow Datasets (`plant_village`, v1.0.2).
* `01_descargar_datos.py` la descarga (unos 870 MB) en `data/plantvillage.zip` y la extrae en `data/raw/`.
* Igual que TFDS, se excluye la carpeta `Background_without_leaves` y solo se leen archivos `.jpg`
  (se ignoran 1 `.png` y 1 `.jpeg`): **54.303 imágenes, 38 clases, 14 cultivos**, todas RGB de 256×256.
* No existe un conjunto de prueba oficial. Por eso se separa un 15 % estratificado en el paso 3 y
  solo se usa en `06_evaluar_modelos.py`.

## 4. Orden de ejecución

```powershell
.\run_all.ps1            # pasos 1 a 6
# o paso a paso:
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe 01_descargar_datos.py
.\.venv\Scripts\python.exe 02_analisis_dataset.py
.\.venv\Scripts\python.exe 03_particionar_datos.py
.\.venv\Scripts\python.exe 04_entrenar_cnn.py
.\.venv\Scripts\python.exe 05_entrenar_transfer.py
.\.venv\Scripts\python.exe 06_evaluar_modelos.py
```

Si `outputs/models/*.pt` ya existe, se puede ejecutar directamente `06_evaluar_modelos.py` para
reproducir las métricas sin volver a entrenar.

## 5. Resultados obtenidos (conjunto de prueba, 8.151 imágenes)

| Métrica | CNN propia (128×128) | MobileNetV2 + fine-tuning (224×224) |
|---|---|---|
| Accuracy | 0,9850 | **0,9957** |
| Precision macro | 0,9809 | **0,9933** |
| Recall macro | 0,9783 | **0,9927** |
| F1 macro | 0,9793 | **0,9930** |
| Recall mínimo por clase | 0,880 (Tomato Early blight) | 0,922 (Corn Cercospora) |
| Errores | 122 | **35** |
| Recall sana vs. enferma | 0,9990 | 0,9988 |
| Parámetros / tamaño | **1,21 M / 4,9 MB** | 2,27 M / 9,3 MB |
| Inferencia CPU (1 imagen)* | **8,7 ms** | 15,0 ms |
| Tiempo de entrenamiento | 34,7 min (30 épocas) | 16,2 min (5 + 12 épocas) |

\* Ryzen 5 7600X, medición única: los tiempos varían entre ejecuciones; las métricas de calidad no.

Detalle en `outputs/metrics/comparacion_modelos.csv`. Ambos modelos cumplen los criterios de éxito
definidos antes de entrenar (`outputs/metrics/criterios_exito.json`). La CNN propia alcanzó el
máximo de 30 épocas sin activar el early stopping, y la fase 2 de MobileNetV2 alcanzó su máximo de 12:
con más cómputo ambas podrían mejorar levemente.

## 6. Decisiones de reproducibilidad y anti-fuga

| Aspecto | Decisión |
|---|---|
| Semilla | `SEED = 42` en `random`, NumPy, PyTorch (CPU/GPU) y en cada worker del DataLoader; cuDNN determinista |
| Partición | 70/15/15 estratificada por clase **y por grupos**: las imágenes casi idénticas (mismo dHash) quedan en la misma partición |
| Duplicados | MD5 por archivo: se elimina la copia exacta dentro de la clase y ambas copias si aparecen en clases distintas (registro en `outputs/splits/limpieza_log.csv`) |
| Verificación | El paso 3 comprueba con `assert` que ninguna ruta, MD5, dHash ni grupo se repite entre particiones |
| Normalización | CNN propia: media y desviación calculadas **solo con entrenamiento**. MobileNetV2: estadísticas de ImageNet |
| Aumento | Solo en el DataLoader de entrenamiento: recorte/zoom aleatorio, volteos horizontal y vertical, rotación de 90°, brillo/contraste |
| Selección | Checkpoint y early stopping según el **F1 macro de validación**; el conjunto de prueba no interviene |
| Registro | `outputs/logs/*.log` (salida completa) y `*_config.json` (hiperparámetros, versiones, GPU) |

## 7. Revisión humana con Label Studio (manual)

Como continuidad con la Evaluación 2, el equipo revisó a mano en Label Studio, en una sesión
conjunta, 73 imágenes del conjunto de prueba (los 35 errores de MobileNetV2 y un acierto por clase),
respondiendo el estado de la hoja y el cultivo sin ver la etiqueta ni la predicción. Este paso no
forma parte del pipeline automático ni modifica los modelos. Todo está en `revision_label_studio/`:

* `imagenes/`: las 73 imágenes con nombre neutro (`revision_001.jpg` … `revision_073.jpg`).
* `clave.csv`: etiqueta del dataset, predicción del modelo y tipo (acierto o error) de cada imagen.
* `export_equipo.csv`: respuestas exportadas de Label Studio.
* `comparar.py`: calcula el acuerdo y el kappa de Cohen con el dataset y con el modelo.

```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe revision_label_studio\comparar.py
```

Resultados e interpretación en la sección 6.4 del informe.

## 8. Fuentes y recursos reutilizados

* Hughes, D. P. y Salathé, M. (2015). *An open access repository of images on plant health to enable
  the development of mobile disease diagnostics through machine learning and crowdsourcing*.
  arXiv:1511.08060. https://arxiv.org/abs/1511.08060
* Dataset sin aumento: https://data.mendeley.com/datasets/tywbtsjrjv/1
  (fuente usada por TensorFlow Datasets: https://www.tensorflow.org/datasets/catalog/plant_village)
* Sandler, M., Howard, A., Zhu, M., Zhmoginov, A. y Chen, L.-C. (2018). *MobileNetV2: Inverted
  Residuals and Linear Bottlenecks*. CVPR. Pesos `MobileNet_V2_Weights.IMAGENET1K_V2` de torchvision.
* PyTorch y torchvision (https://pytorch.org), scikit-learn, NumPy, pandas, Matplotlib, Pillow.
* Label Studio Community (HumanSignal): https://labelstud.io/guide/
* Código adaptado de documentación oficial: `seed_worker` y el uso de `torch.Generator` en el
  DataLoader siguen la guía de reproducibilidad de PyTorch
  (https://pytorch.org/docs/stable/notes/randomness.html). El dHash sigue la descripción de
  N. Krawetz, *Kind of Like That* (Hacker Factor, 2013).

## 9. Contribución del equipo

| Integrante | Contribución |
|---|---|
| Bastián Lienlaf | Diseño y entrenamiento de la CNN propia (`04_entrenar_cnn.py`); configuración del proyecto y revisión manual en Label Studio; análisis de la revisión (`comparar.py`) |
| Eliazar Lagos | Transferencia de aprendizaje con MobileNetV2, fase congelada y *fine-tuning* (`05_entrenar_transfer.py`); revisión manual en Label Studio; evaluación final y figuras (`06_evaluar_modelos.py`) |
| Juan Espinoza | Recolección de datos y verificación de la fuente TFDS (`01_descargar_datos.py`); análisis exploratorio (`02_analisis_dataset.py`); README y `requirements.txt` |
| Todo el equipo | Preparación de datos: limpieza de duplicados, partición sin fuga y aumento (`03_particionar_datos.py`); criterios de éxito; sesión conjunta de revisión en Label Studio; redacción y revisión del informe |
