"""
Carga de datos, transformaciones y DataLoaders.

Reglas anti-fuga aplicadas aquí:
  * El aumento de datos (transformaciones aleatorias) SOLO se usa en el
    DataLoader de entrenamiento. Validación y prueba usan una transformación
    determinista (redimensionar + normalizar).
  * La normalización de la CNN propia usa media/desviación calculadas
    únicamente sobre el conjunto de entrenamiento (outputs/splits/norm_stats.json).
"""
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import config as C
from .utils import load_json, seed_worker


# --------------------------------------------------------------------------
# Particiones
# --------------------------------------------------------------------------
def load_classes() -> list[str]:
    return load_json(C.SPLITS_DIR / "classes.json")


def load_split(name: str) -> pd.DataFrame:
    """Lee la partición 'train' | 'val' | 'test' generada por 03_particionar_datos.py."""
    return pd.read_csv(C.SPLITS_DIR / f"{name}.csv")


def load_norm_stats() -> tuple[tuple, tuple]:
    s = load_json(C.SPLITS_DIR / "norm_stats.json")
    return tuple(s["mean"]), tuple(s["std"])


def list_class_images(class_name: str, images_dir: Path = C.IMAGES_DIR) -> list[Path]:
    """Imágenes .jpg de una clase. Igual que TFDS (patrón *.[jJ][pP][gG]) se ignoran
    los 2 archivos con otra extensión (un .png y un .jpeg), quedando 54.303 imágenes."""
    return sorted(f for f in (images_dir / class_name).iterdir() if f.is_file() and f.suffix.lower() == ".jpg")


def pretty_class(name: str) -> str:
    """'Tomato___Late_blight' -> 'Tomato · Late blight' (para gráficos)."""
    crop, _, disease = name.partition("___")
    return f"{crop.replace('_', ' ').replace(',', '')} · {disease.replace('_', ' ')}"


def is_healthy(name: str) -> bool:
    return name.endswith("___healthy")


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------
class PlantVillageDataset(Dataset):
    """Lee imágenes desde disco a partir de un DataFrame (columnas: path, label_idx)."""

    def __init__(self, df: pd.DataFrame, transform=None, images_dir: Path = C.IMAGES_DIR):
        self.paths = df["path"].tolist()
        self.labels = df["label_idx"].astype(int).tolist()
        self.transform = transform
        self.images_dir = Path(images_dir)

    def __len__(self):
        return len(self.paths)

    def load_image(self, i: int) -> Image.Image:
        return Image.open(self.images_dir / self.paths[i]).convert("RGB")

    def __getitem__(self, i):
        img = self.load_image(i)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


# --------------------------------------------------------------------------
# Transformaciones
# --------------------------------------------------------------------------
def augmentation_ops(img_size: int) -> list:
    """
    Aumentos geométricos y fotométricos (solo entrenamiento).

    * RandomResizedCrop(scale 0.80-1.0): zoom/traslación leve. Recorta en vez de
      rotar libremente, así no aparecen esquinas de relleno (artefacto que ya
      evitamos en la Evaluación 2).
    * Volteo horizontal y vertical: la orientación de la hoja en la foto no
      cambia su diagnóstico.
    * Rotación de 0/90/180/270°: idem, sin relleno.
    * ColorJitter moderado de brillo/contraste: simula variaciones de luz. No se
      altera el tono (hue) porque el color de la lesión es información clínica.
    """
    return [
        T.RandomResizedCrop(img_size, scale=(0.80, 1.0), ratio=(0.9, 1.1), antialias=True),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomChoice([T.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1, hue=0.0),
    ]


def build_transforms(img_size: int, mean, std, train: bool):
    norm = [T.ToTensor(), T.Normalize(mean, std)]
    if train:
        return T.Compose(augmentation_ops(img_size) + norm)
    return T.Compose([T.Resize((img_size, img_size), antialias=True)] + norm)


def make_loader(df, transform, batch_size, shuffle, seed=C.SEED, num_workers=C.NUM_WORKERS):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(
        PlantVillageDataset(df, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=g,
        drop_last=False,
    )


def build_loaders(img_size: int, batch_size: int, mean, std, include_test: bool = False):
    """Loaders de train (con aumento) y val (sin aumento). Test solo si se pide
    explícitamente (únicamente en 06_evaluar_modelos.py)."""
    loaders = {
        "train": make_loader(load_split("train"), build_transforms(img_size, mean, std, True),
                             batch_size, shuffle=True),
        "val": make_loader(load_split("val"), build_transforms(img_size, mean, std, False),
                           batch_size * 2, shuffle=False),
    }
    if include_test:
        loaders["test"] = make_loader(load_split("test"), build_transforms(img_size, mean, std, False),
                                      batch_size * 2, shuffle=False)
    return loaders
