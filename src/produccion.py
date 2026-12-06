"""
Utilidades de la Evaluación 4 (optimización y comparación de variantes).

* Caché de imágenes redimensionadas a 224x224 (uint8) en data/cache/, para no
  decodificar 8.151 JPEG en cada variante. El preprocesamiento es el mismo del
  servicio (app/inference.py), idéntico al de la Evaluación 3.
* Métricas de calidad comunes a todas las variantes.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, recall_score

from app.inference import normalize, resize_rgb
from . import config as C
from .data import is_healthy, load_classes, load_split
from .models import build_mobilenet_v2


def load_source_model(device="cpu"):
    """Checkpoint de la Evaluación 3 (MobileNetV2 + fine-tuning), en FP32 y modo eval."""
    ckpt = torch.load(C.PROD_SOURCE_CKPT, map_location=device, weights_only=False)
    model = build_mobilenet_v2(len(ckpt["classes"]), dropout=C.TL_CFG["dropout"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def _load_resized(path, size):
    with Image.open(C.IMAGES_DIR / path) as im:
        return resize_rgb(im, size)


def cached_split(name: str, size: int = 224, n: int | None = None, seed: int = C.SEED):
    """Devuelve (imágenes uint8 N x size x size x 3, etiquetas, DataFrame).
    Con n, toma una muestra aleatoria reproducible de la partición."""
    df = load_split(name).reset_index(drop=True)
    if n is not None and n < len(df):
        df = df.sample(n=n, random_state=seed).reset_index(drop=True)
    tag = f"{name}_{size}" + (f"_n{n}_s{seed}" if n else "")
    path = C.CACHE_DIR / f"{tag}.npy"
    if path.exists():
        imgs = np.load(path, mmap_mode="r")
    else:
        with ThreadPoolExecutor(8) as ex:
            imgs = np.stack(list(ex.map(lambda p: _load_resized(p, size), df["path"])))
        np.save(path, imgs)
    return imgs, df["label_idx"].to_numpy(), df


def batches(imgs, mean, std, bs):
    for i in range(0, len(imgs), bs):
        yield normalize(np.asarray(imgs[i:i + bs]), mean, std)


def quality_metrics(y, yp, classes=None) -> dict:
    classes = classes or load_classes()
    healthy = np.array([is_healthy(c) for c in classes])
    _, _, f1, _ = precision_recall_fscore_support(y, yp, average="macro", zero_division=0)
    rec = recall_score(y, yp, labels=range(len(classes)), average=None, zero_division=0)
    yb, ypb = ~healthy[y], ~healthy[yp]
    return {
        "accuracy": round(float(accuracy_score(y, yp)), 4),
        "f1_macro": round(float(f1), 4),
        "recall_min_clase": round(float(rec.min()), 4),
        "clase_recall_min": classes[int(rec.argmin())],
        "recall_sana_enferma": round(float(recall_score(yb, ypb, zero_division=0)), 4),
        "errores": int((y != yp).sum()),
    }


def predict_logits(run_fn, imgs, mean, std, bs) -> np.ndarray:
    """run_fn: lote float32 (N,3,H,W) -> logits (N, clases)."""
    return np.concatenate([run_fn(x) for x in batches(imgs, mean, std, bs)])


def torch_runner(model):
    @torch.no_grad()
    def run(x):
        return model(torch.from_numpy(x)).numpy()
    return run


def ort_runner(session):
    name = session.get_inputs()[0].name

    def run(x):
        return session.run(None, {name: x})[0]
    return run


def as_table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)
