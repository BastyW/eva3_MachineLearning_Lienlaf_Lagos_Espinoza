"""
Preprocesamiento e inferencia con ONNX Runtime (sin PyTorch).

El preprocesamiento replica exactamente la transformación de prueba de la
Evaluación 3 (torchvision: Resize bilineal 224x224 + ToTensor + Normalize con
estadísticas de ImageNet). 07_exportar_onnx.py verifica que la diferencia es 0.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resize_rgb(img: Image.Image, size: int) -> np.ndarray:
    """Imagen PIL -> arreglo uint8 (size, size, 3)."""
    return np.asarray(img.convert("RGB").resize((size, size), Image.BILINEAR), dtype=np.uint8)


def normalize(batch_hwc_uint8: np.ndarray, mean, std) -> np.ndarray:
    """(N, H, W, 3) uint8 -> (N, 3, H, W) float32 normalizado."""
    x = batch_hwc_uint8.astype(np.float32) / np.float32(255.0)
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def make_session(model_path: Path, threads: int | None = None) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])


def pretty_class(name: str) -> str:
    crop, _, disease = name.partition("___")
    return f"{crop.replace('_', ' ').replace(',', '')} · {disease.replace('_', ' ')}"


class ModeloInvalido(RuntimeError):
    """El artefacto no coincide con su ficha (hash, clases o forma de entrada)."""


class Clasificador:
    """Carga un artefacto ONNX publicado en modelos/<version>/ junto a su ficha (model_card.json)."""

    def __init__(self, model_dir: Path, threads: int | None = None, verify_hash: bool = True):
        model_dir = Path(model_dir)
        card_path = model_dir / "model_card.json"
        if not card_path.exists():
            raise ModeloInvalido(f"No existe la ficha del modelo: {card_path}")
        self.card = json.loads(card_path.read_text(encoding="utf-8"))
        self.model_path = model_dir / self.card["archivo"]
        if not self.model_path.exists():
            raise ModeloInvalido(f"No existe el artefacto: {self.model_path}")
        if verify_hash and sha256_file(self.model_path) != self.card["sha256"]:
            raise ModeloInvalido("El SHA-256 del artefacto no coincide con model_card.json")

        pre = self.card["preprocesamiento"]
        self.size, self.mean, self.std = int(pre["tamano"]), pre["media"], pre["desviacion"]
        self.classes: list[str] = self.card["clases"]

        self.session = make_session(self.model_path, threads)
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        if list(inp.shape[1:]) != [3, self.size, self.size]:
            raise ModeloInvalido(f"Forma de entrada inesperada {inp.shape}")
        n_out = self.session.get_outputs()[0].shape[-1]
        if n_out != len(self.classes):
            raise ModeloInvalido(f"El modelo entrega {n_out} salidas y la ficha declara {len(self.classes)} clases")

    @property
    def version(self) -> str:
        return self.card["version"]

    def logits(self, batch: np.ndarray) -> np.ndarray:
        return self.session.run(None, {self.input_name: batch})[0]

    def predict(self, img: Image.Image, top_k: int = 3) -> dict:
        t0 = time.perf_counter()
        x = normalize(resize_rgb(img, self.size)[None], self.mean, self.std)
        t1 = time.perf_counter()
        prob = softmax(self.logits(x))[0]
        t2 = time.perf_counter()
        order = np.argsort(prob)[::-1][:top_k]
        best = self.classes[order[0]]
        crop, _, condition = best.partition("___")
        return {
            "clase": best,
            "clase_legible": pretty_class(best),
            "cultivo": crop.replace("_", " ").replace(",", ""),
            "estado": "sana" if condition == "healthy" else "enferma",
            "confianza": round(float(prob[order[0]]), 4),
            "top": [{"clase": self.classes[i], "clase_legible": pretty_class(self.classes[i]),
                     "probabilidad": round(float(prob[i]), 4)} for i in order],
            "tiempos_ms": {"preprocesamiento": round(1000 * (t1 - t0), 2),
                           "modelo": round(1000 * (t2 - t1), 2)},
        }
