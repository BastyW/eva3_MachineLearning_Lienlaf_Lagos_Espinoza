# Diagnóstico de enfermedades en hojas (PlantVillage) · Evaluaciones 3 y 4

[![CI](https://github.com/BastyW/eva3_MachineLearning_Lienlaf_Lagos_Espinoza/actions/workflows/ci.yml/badge.svg)](https://github.com/BastyW/eva3_MachineLearning_Lienlaf_Lagos_Espinoza/actions/workflows/ci.yml)

**Asignatura:** Machine Learning (INACAP), Unidades 3 y 4
**Equipo:** Bastián Lienlaf, Eliazar Lagos, Juan Espinoza

A partir de la foto de una hoja, el sistema indica el cultivo y si la hoja está sana o qué
enfermedad presenta (38 clases de PlantVillage).

* **Evaluación 3** (secciones 1 a 9): se entrenan y comparan una CNN propia y MobileNetV2 con
  transferencia de aprendizaje.
* **Evaluación 4** (sección 10): el mejor modelo de la Evaluación 3 se exporta a ONNX, se optimiza
  (cuantización y poda), se publica como artefacto versionado y se sirve con una API REST y una
  página web, con pruebas automáticas e integración continua en GitHub Actions.

Inicio rápido del servicio (Windows, sin GPU ni PyTorch):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-servicio.txt -r requirements-dev.txt
.\iniciar_servicio.ps1          # abrir http://127.0.0.1:8000
```

---

En la Evaluación 3 se comparan dos enfoques sobre el mismo conjunto de prueba:

1. **CNN propia** entrenada desde cero (4 bloques convolucionales, 1,2 M de parámetros, entrada 128×128).
2. **MobileNetV2 preentrenada en ImageNet** con transferencia de aprendizaje: una fase con el
   extractor congelado y otra de *fine-tuning* (entrada 224×224).

Además, el equipo revisa a mano una muestra de predicciones en **Label Studio**, la herramienta de
etiquetado de la Evaluación 2 (sección 7).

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
│   ├── figures/                 figuras de los informes (01 … 11 Eva 3; 12 … 14 Eva 4)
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

---

## 10. Evaluación 4: implementación del modelo

### 10.1 Qué se entrega

| Elemento | Ubicación |
|---|---|
| Modelo de producción (ONNX INT8 estática, 2,65 MB) | `modelos/1.0.0/plantvillage_mobilenetv2_int8_estatica_v1.0.0.onnx` |
| Ficha del modelo (SHA-256, preprocesamiento, clases, métricas, limitaciones) | `modelos/1.0.0/model_card.json` |
| API REST + página web | `app/` (FastAPI + ONNX Runtime) |
| Pruebas automáticas (26) | `tests/` |
| Integración continua | `.github/workflows/ci.yml` |
| Variantes optimizadas y mediciones | `outputs/optimizacion/` |
| Evidencia de pruebas del servicio y capturas | `outputs/servicio/` |
| Imágenes de ejemplo (válidas e inválidas) | `ejemplos/` |
| Diagrama de arquitectura | `outputs/figures/14_arquitectura.png` (generado por `docs/arquitectura.py`) |

Versión entregada: último commit de la rama `main`
(https://github.com/BastyW/eva3_MachineLearning_Lienlaf_Lagos_Espinoza/tree/main), con el
modelo publicado `modelos/1.0.0/`.

### 10.2 Estructura añadida

```
├── 07_exportar_onnx.py          exporta MobileNetV2 a ONNX y verifica consistencia con PyTorch
├── 08_optimizar_modelos.py      cuantización INT8 dinámica y estática; poda 50 % + ajuste fino
├── 09_comparar_variantes.py     calidad, tamaño, latencia (media/p95) y RAM; selección automática
├── 10_publicar_modelo.py        publica la variante elegida en modelos/<versión>/ + ejemplos/
├── 11_probar_servicio.py        cliente HTTP: 9 solicitudes válidas, 4 inválidas y latencia
├── iniciar_servicio.ps1         arranca uvicorn
├── requirements-servicio.txt    dependencias del servicio (sin PyTorch)
├── requirements-dev.txt         pytest y httpx
├── .env.example                 variables de configuración (copiar como .env)
├── pytest.ini
├── app/
│   ├── main.py                  FastAPI: rutas, validación, errores, registro de eventos
│   ├── inference.py             carga del modelo, verificación SHA-256, preprocesamiento e inferencia
│   ├── validation.py            validación de tipo, tamaño, formato y dimensiones
│   ├── config.py                configuración por variables de entorno
│   └── static/index.html        página web
├── modelos/1.0.0/               artefacto de producción + model_card.json
├── ejemplos/                    validas/, invalidas/, esperado.json
├── tests/                       test_modelo.py, test_api.py, conftest.py
├── src/produccion.py            utilidades de evaluación y benchmark (pasos 07–10)
├── src/bench_worker.py          medición aislada de latencia y RAM (un proceso por variante)
└── docs/arquitectura.py         genera la figura 14
```

### 10.3 Instalación

El servicio solo necesita `requirements-servicio.txt` (ONNX Runtime, NumPy, Pillow, FastAPI,
Uvicorn): no requiere PyTorch, GPU ni el dataset. Probado en Windows 11 y Ubuntu (CI) con Python 3.13.

```powershell
git clone https://github.com/BastyW/eva3_MachineLearning_Lienlaf_Lagos_Espinoza.git
cd eva3_MachineLearning_Lienlaf_Lagos_Espinoza
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-servicio.txt -r requirements-dev.txt
```

Para reproducir la optimización (pasos 07 a 10) se necesita además el entorno completo de la
sección 2 (`requirements.txt` incluye ONNX, onnxscript y psutil) y los datos de la sección 3.

### 10.4 Configuración

Toda la configuración se lee de variables de entorno o de un archivo `.env` (copiar
`.env.example`). `.env` está en `.gitignore`: las claves nunca se suben al repositorio.

| Variable | Valor por defecto | Uso |
|---|---|---|
| `MODELO_VERSION` | `1.0.0` | carpeta de `modelos/` que se carga (permite volver a una versión anterior) |
| `MAX_MB` | `5` | tamaño máximo del archivo |
| `LADO_MIN_PX` / `LADO_MAX_PX` | `32` / `6000` | dimensiones aceptadas |
| `UMBRAL_REVISION` | `0.90` | bajo esta confianza la respuesta sugiere revisión humana |
| `ORT_HILOS` | `4` | hilos de CPU de ONNX Runtime |
| `LOG_PATH` | `logs/servicio.log` | registro de eventos (JSON por línea, rotativo) |
| `API_KEY` | sin definir | si se define, `POST /predict` exige la cabecera `X-API-Key` |

### 10.5 Ejecución del servicio

```powershell
.\iniciar_servicio.ps1                       # http://127.0.0.1:8000, solo este equipo
.\iniciar_servicio.ps1 -Direccion 0.0.0.0    # accesible desde la red local
# equivalente en cualquier sistema:
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

| Ruta | Descripción |
|---|---|
| `GET /` | página web: arrastrar una foto y ver clase, confianza, top 3 y tiempos |
| `POST /predict` | campo de formulario `imagen` (JPEG o PNG, máx. 5 MB) |
| `GET /health` | estado del servicio y versión del modelo cargado |
| `GET /version` | ficha del modelo, número de clases, umbral y límites de entrada |
| `GET /docs` | documentación interactiva (OpenAPI) |

El modelo se carga una sola vez al iniciar, se verifica su SHA-256 contra `model_card.json` y no
se reentrena nada. Cada respuesta incluye las cabeceras `X-Request-ID` y `X-Tiempo-ms`.

### 10.6 Ejemplo de solicitud y respuesta

```powershell
curl.exe -F "imagen=@ejemplos/validas/05_Potato___Late_blight.jpg;type=image/jpeg" http://127.0.0.1:8000/predict
```

```json
{
  "request_id": "bdde61b37154",
  "modelo": {"version": "1.0.0", "variante": "ONNX INT8 estática"},
  "clase": "Potato___Late_blight",
  "clase_legible": "Potato · Late blight",
  "cultivo": "Potato",
  "estado": "enferma",
  "confianza": 0.9871,
  "top": [
    {"clase": "Potato___Late_blight", "clase_legible": "Potato · Late blight", "probabilidad": 0.9871},
    {"clase": "Tomato___Late_blight", "clase_legible": "Tomato · Late blight", "probabilidad": 0.0128},
    {"clase": "Tomato___Early_blight", "clase_legible": "Tomato · Early blight", "probabilidad": 0.0}
  ],
  "revision_humana": false,
  "mensaje": "Predicción con confianza alta.",
  "tiempos_ms": {"preprocesamiento": 1.19, "modelo": 1.63, "total_servidor": 14.41}
}
```

Entrada inválida (imagen de 16×16 px):

```json
HTTP 422
{"error": "imagen_muy_pequena", "detalle": "La imagen mide 16x16 px; el mínimo es 32 px por lado.", "request_id": "ec7331f42ef0"}
```

Desde Python:

```python
import httpx
with open("ejemplos/validas/01_Apple___healthy.jpg", "rb") as f:
    r = httpx.post("http://127.0.0.1:8000/predict", files={"imagen": ("hoja.jpg", f, "image/jpeg")})
print(r.status_code, r.json()["clase_legible"], r.json()["confianza"])
```

Validaciones y códigos de error:

| Caso | HTTP | `error` |
|---|---|---|
| archivo vacío | 400 | `archivo_vacio` |
| no autorizado (solo con `API_KEY`) | 401 | `no_autorizado` |
| más de `MAX_MB` | 413 | `archivo_demasiado_grande` |
| más de `LADO_MAX_PX` por lado | 413 | `dimensiones_excesivas` |
| extensión distinta de .jpg/.jpeg/.png | 415 | `extension_no_permitida` |
| tipo de contenido no permitido | 415 | `tipo_no_permitido` |
| formato real distinto de JPEG/PNG (p. ej. GIF renombrado) | 415 | `formato_no_permitido` |
| contenido que no es una imagen o archivo truncado | 422 | `imagen_invalida` |
| menos de `LADO_MIN_PX` por lado | 422 | `imagen_muy_pequena` |
| falta el campo `imagen` | 422 | `solicitud_invalida` |
| error inesperado | 500 | `error_interno` |

### 10.7 Pruebas

```powershell
.\.venv\Scripts\python.exe -m pytest -v          # 26 pruebas, no requiere el servicio en marcha
# con el servicio en marcha, demostración HTTP completa:
$env:PYTHONIOENCODING="utf-8"; .\.venv\Scripts\python.exe 11_probar_servicio.py
```

* `tests/test_modelo.py`: ficha del modelo, carga, rechazo de un modelo alterado (SHA-256),
  preprocesamiento, regresión contra `ejemplos/esperado.json`, lote = individual, determinismo.
* `tests/test_api.py`: `/health`, `/version`, página web, predicciones válidas (JPEG y PNG) y todos
  los casos inválidos de la tabla anterior, clave de API y registro sin nombres de archivo.
* `11_probar_servicio.py` guarda en `outputs/servicio/` la tabla de solicitudes
  (`pruebas_servicio.md/.csv/.json`) y una copia del registro de eventos.

Resultado de la demostración (servicio local, Ryzen 5 7600X): 9 de 9 solicitudes válidas
respondidas con HTTP 200 (9 clases distintas, 8 correctas; el caso difícil 09 se predice como
Tomato healthy con confianza 0,85 y se marca para revisión humana), 4 de 4 inválidas rechazadas
(422 o 413) y latencia de la API de 3,9 ms de media y 4,4 ms en p95 (50 solicitudes).

### 10.8 Integración continua

`.github/workflows/ci.yml` se ejecuta en cada `push` y `pull_request` (y a mano desde Actions):

1. Instala Python 3.13 y las dependencias versionadas del servicio.
2. Ejecuta `pytest` (carga del modelo, inferencia y entradas inválidas).
3. Levanta el servicio con uvicorn y hace una prueba de humo HTTP (`/health`, una predicción
   válida y una inválida que debe devolver 422).
4. Guarda como artefacto `evidencia-ci` el reporte JUnit, las dependencias instaladas y las respuestas.

### 10.9 Reproducir la optimización (pasos 07 a 10)

Requiere el entorno de la sección 2, los datos y `outputs/models/mobilenetv2_ft_best.pt`.

```powershell
$env:PYTHONIOENCODING="utf-8"
.\.venv\Scripts\python.exe 07_exportar_onnx.py       # ONNX FP32 + consistencia con PyTorch
.\.venv\Scripts\python.exe 08_optimizar_modelos.py   # INT8 dinámica, INT8 estática, poda 50 % + ajuste
.\.venv\Scripts\python.exe 09_comparar_variantes.py  # tabla comparativa, selección, figuras 12 y 13
.\.venv\Scripts\python.exe 10_publicar_modelo.py     # modelos/1.0.0/ y ejemplos/
.\.venv\Scripts\python.exe docs\arquitectura.py      # figura 14
```

Resultados en el conjunto de prueba (8.151 imágenes) y latencia en CPU (Ryzen 5 7600X, 4 hilos,
lote 1, 20 de calentamiento + 3 × 300 mediciones):

| Variante | Tamaño | F1 macro | Errores | Latencia media | p95 | RAM pico |
|---|---|---|---|---|---|---|
| PyTorch FP32 (Eva 3) | 9,34 MB | 0,9927 | 36 | 8,80 ms | 10,27 ms | 666,6 MB |
| ONNX FP32 | 9,06 MB | 0,9927 | 36 | 1,88 ms | 2,66 ms | 131,0 MB |
| ONNX INT8 dinámica | 2,46 MB | 0,9476 | 343 | 69,36 ms | 75,38 ms | 135,0 MB |
| **ONNX INT8 estática (producción)** | **2,65 MB** | **0,9928** | 39 | **0,89 ms** | **1,17 ms** | **118,0 MB** |
| ONNX poda 50 % + ajuste | 9,06 MB | 0,9903 | 56 | 1,92 ms | 2,74 ms | 130,6 MB |

Detalle en `outputs/optimizacion/comparacion_variantes.md` y `seleccion.json`. La Evaluación 3
reportó 35 errores porque evaluó en GPU con precisión mixta (fp16); en CPU fp32 son 36.

### 10.10 Actualización del modelo y del servicio

1. Entrenar u optimizar la nueva variante y publicarla con `10_publicar_modelo.py` en una carpeta
   nueva `modelos/<versión>/` (cambiando `PROD_VERSION` en `src/config.py`), sin borrar la anterior.
2. Actualizar `ejemplos/esperado.json` y abrir un pull request: la CI debe pasar en verde.
3. Fusionar a `main`, actualizar el equipo del vivero (`git pull`) y reiniciar el servicio con
   `MODELO_VERSION=<versión>`.
4. Verificar `GET /health` (versión cargada) y revisar `logs/servicio.log`.

Reversión: volver a definir `MODELO_VERSION` con la versión anterior (sigue en `modelos/`) y
reiniciar; para revertir código, `git revert` del commit problemático (o `git checkout <commit anterior>`).

### 10.11 Acceso y seguridad

* Por defecto el servicio escucha solo en `127.0.0.1`. Con `-Direccion 0.0.0.0` queda disponible
  en la red local (`http://<IP del equipo>:8000`); para exponerlo fuera se recomienda un proxy con
  HTTPS y definir `API_KEY`.
* El registro (`logs/servicio.log`) guarda la hora, el identificador de la solicitud, tamaño y
  dimensiones, clase, confianza y tiempos. No guarda imágenes ni nombres de archivo.
* No hay credenciales en el repositorio: `API_KEY` se define solo en `.env` o en el entorno.

### 10.12 Limitaciones

* El modelo se entrenó con fotos de laboratorio (una hoja sobre fondo uniforme); con fotos de
  campo la precisión puede bajar y no se midió.
* Solo conoce las 38 clases de PlantVillage: una hoja de otro cultivo, o algo que no es una hoja,
  recibe igualmente una de esas clases (la confianza baja ayuda a detectarlo, pero no siempre).
* Las latencias se midieron en un único equipo (Ryzen 5 7600X); en otro hardware cambian.
* La cuantización INT8 estática cambia 17 de 8.151 predicciones respecto del modelo original
  (coincidencia de 99,79 %).
* El servicio es un prototipo de un solo proceso, sin HTTPS propio ni límite de solicitudes por cliente.

### 10.13 Fuentes adicionales (Evaluación 4)

* ONNX (https://onnx.ai) y ONNX Runtime, incluida su guía de cuantización
  (https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html).
* PyTorch: `torch.onnx.export` y `torch.nn.utils.prune` (https://pytorch.org/docs/stable/).
* FastAPI (https://fastapi.tiangolo.com), Uvicorn (https://www.uvicorn.org), Pillow,
  pytest, httpx, psutil, GitHub Actions.

### 10.14 Contribución del equipo (Evaluación 4)

| Integrante | Contribución |
|---|---|
| Bastián Lienlaf | Exportación a ONNX y consistencia (07); cuantización y poda (08); benchmark y selección (09) |
| Eliazar Lagos | API FastAPI, validación de entradas y registro de eventos (`app/`); página web; despliegue local y capturas |
| Juan Espinoza | Pruebas automáticas (`tests/`), integración continua (`ci.yml`), demostración HTTP (11) y README |
| Todo el equipo | Requisitos de inferencia, arquitectura, plan de implementación, publicación del modelo (10) e informe |
