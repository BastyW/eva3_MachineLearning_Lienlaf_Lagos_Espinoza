"""
Configuración central del proyecto (rutas, semilla e hiperparámetros).

Todos los scripts importan desde aquí para que una sola fuente de verdad
controle la reproducibilidad. Cualquier cambio de hiperparámetros debe
hacerse en este archivo y queda registrado en outputs/logs/*.json.
"""
from pathlib import Path

# --------------------------------------------------------------------------
# Rutas
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_ZIP = DATA_DIR / "plantvillage.zip"
RAW_DIR = DATA_DIR / "raw"                       # imágenes extraídas
IMAGES_DIR = RAW_DIR / "Plant_leave_diseases_dataset_without_augmentation"

OUT_DIR = ROOT / "outputs"
SPLITS_DIR = OUT_DIR / "splits"                  # CSV con la partición
FIG_DIR = OUT_DIR / "figures"
METRICS_DIR = OUT_DIR / "metrics"
MODELS_DIR = OUT_DIR / "models"
LOGS_DIR = OUT_DIR / "logs"

for _d in (DATA_DIR, OUT_DIR, SPLITS_DIR, FIG_DIR, METRICS_DIR, MODELS_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------
# Datos
# --------------------------------------------------------------------------
# Misma fuente que usa TensorFlow Datasets (tfds 'plant_village' v1.0.2).
DATA_URL = (
    "https://data.mendeley.com/public-files/datasets/tywbtsjrjv/files/"
    "d5652a28-c1d8-4b76-97f3-72fb80f94efc/file_downloaded"
)
# TFDS descarta esta carpeta porque no pertenece al PlantVillage original.
EXCLUDED_FOLDERS = {"Background_without_leaves"}

SEED = 42
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# --------------------------------------------------------------------------
# CNN propia (desde cero)
# --------------------------------------------------------------------------
CNN_CFG = {
    "img_size": 128,          # 256 -> 128: 4x menos píxeles, suficiente para lesiones visibles
    "batch_size": 64,
    "epochs": 30,             # máximo; early stopping decide el punto de corte
    "lr": 1e-3,
    "weight_decay": 1e-4,     # regularización L2 (AdamW)
    "dropout": 0.4,
    "patience": 5,            # early stopping sobre F1 macro de validación
    "label_smoothing": 0.0,
}

# --------------------------------------------------------------------------
# Transferencia de aprendizaje (MobileNetV2 preentrenada en ImageNet)
# --------------------------------------------------------------------------
TL_CFG = {
    "img_size": 224,          # 256 -> 224: resolución nativa de preentrenamiento ImageNet
    "batch_size": 64,
    "dropout": 0.3,
    "weight_decay": 1e-4,
    # Fase 1: extractor congelado, solo se entrena la cabeza
    "frozen_epochs": 5,
    "frozen_lr": 1e-3,
    # Fase 2: fine-tuning de los últimos bloques con LR 10x menor
    "ft_epochs": 12,
    "ft_lr": 1e-4,
    "ft_unfreeze_from": 14,   # se descongelan features[14:] (últimos 4 bloques residuales invertidos + conv 1x1 final)
    "patience": 4,
}

# Estadísticas de ImageNet (exigidas por los pesos preentrenados)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# Criterios de éxito (definidos ANTES de entrenar; ver README / informe)
SUCCESS_CRITERIA = {
    "f1_macro_min": 0.90,        # rendimiento global balanceado entre 38 clases
    "recall_min_per_class": 0.80,  # ninguna enfermedad debe pasar desapercibida >20 %
    "healthy_vs_disease_recall_min": 0.95,  # detectar hoja enferma (tarea de negocio)
}

NUM_WORKERS = 8
