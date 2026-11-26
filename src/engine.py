"""Bucle de entrenamiento/evaluación con early stopping y checkpoint del mejor modelo."""
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn

from .utils import save_json


def _autocast(device):
    # Precisión mixta (float16) en GPU: ~2x más rápido y menos memoria.
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda")


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, train_mode_fn=None):
    model.train()
    if train_mode_fn is not None:
        train_mode_fn(model)
    total_loss, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        n += y.size(0)
    return {"loss": total_loss / n, "acc": correct / n}


@torch.no_grad()
def predict(model, loader, device, criterion=None):
    """Devuelve etiquetas reales, predichas, probabilidades y (opcional) pérdida media."""
    model.eval()
    ys, probs, total_loss, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with _autocast(device):
            logits = model(x)
        if criterion is not None:
            total_loss += criterion(logits.float(), y).item() * y.size(0)
        n += y.size(0)
        ys.append(y.cpu().numpy())
        probs.append(torch.softmax(logits.float(), dim=1).cpu().numpy())
    y_true = np.concatenate(ys)
    y_prob = np.concatenate(probs)
    out = {"y_true": y_true, "y_prob": y_prob, "y_pred": y_prob.argmax(1)}
    if criterion is not None:
        out["loss"] = total_loss / n
    return out


def evaluate(model, loader, criterion, device):
    r = predict(model, loader, device, criterion)
    return {
        "loss": r["loss"],
        "acc": float((r["y_pred"] == r["y_true"]).mean()),
        "f1_macro": float(f1_score(r["y_true"], r["y_pred"], average="macro")),
    }


class EarlyStopping:
    """Detiene el entrenamiento si la métrica monitoreada (F1 macro de validación)
    no mejora durante `patience` épocas consecutivas."""

    def __init__(self, patience: int, min_delta: float = 1e-4):
        self.patience, self.min_delta = patience, min_delta
        self.best, self.counter = -np.inf, 0

    def step(self, value: float) -> bool:
        """Devuelve True si hubo mejora."""
        if value > self.best + self.min_delta:
            self.best, self.counter = value, 0
            return True
        self.counter += 1
        return False

    @property
    def should_stop(self) -> bool:
        return self.counter >= self.patience


def fit(model, loaders, optimizer, device, epochs, patience, ckpt_path: Path,
        history: list | None = None, phase: str = "", scheduler=None,
        criterion=None, train_mode_fn=None, extra_ckpt: dict | None = None):
    """
    Entrena `epochs` épocas como máximo. En cada época:
      1) entrena con aumento, 2) evalúa en validación, 3) guarda el checkpoint
      si mejora el F1 macro de validación, 4) aplica early stopping.
    El conjunto de prueba NO participa.
    """
    criterion = criterion or nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    history = history if history is not None else []
    stopper = EarlyStopping(patience)
    start_epoch = len(history)

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        tr = train_one_epoch(model, loaders["train"], criterion, optimizer, scaler, device, train_mode_fn)
        va = evaluate(model, loaders["val"], criterion, device)
        lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step(va["f1_macro"])
        improved = stopper.step(va["f1_macro"])
        if improved:
            torch.save({"state_dict": model.state_dict(), "epoch": start_epoch + ep,
                        "val": va, "phase": phase, **(extra_ckpt or {})}, ckpt_path)
        row = {"epoch": start_epoch + ep, "phase": phase, "lr": lr,
               "train_loss": tr["loss"], "train_acc": tr["acc"],
               "val_loss": va["loss"], "val_acc": va["acc"], "val_f1_macro": va["f1_macro"],
               "seconds": round(time.perf_counter() - t0, 1), "best": improved}
        history.append(row)
        print(f"[{phase}] época {start_epoch + ep:>2} | lr {lr:.1e} | "
              f"train loss {tr['loss']:.4f} acc {tr['acc']:.4f} | "
              f"val loss {va['loss']:.4f} acc {va['acc']:.4f} f1 {va['f1_macro']:.4f} | "
              f"{row['seconds']}s {'*' if improved else ''}", flush=True)
        if stopper.should_stop:
            print(f"[{phase}] Early stopping: {patience} épocas sin mejora de F1 macro en validación.")
            break
    return history


def save_history(history, path: Path):
    save_json(history, path)
