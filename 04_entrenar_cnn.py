"""
Paso 4 · Entrenamiento de la CNN propia desde cero (Etapas C y D, criterios 3.1.2 y 3.1.4).

* Entrada 128x128, normalizada con media/desv. del conjunto de entrenamiento.
* Aumento de datos solo en entrenamiento.
* Pérdida: entropía cruzada. Optimizador: AdamW (lr 1e-3, weight decay 1e-4).
* Contra sobreajuste: dropout 0.4, weight decay (L2), BatchNorm, aumento de datos,
  early stopping (paciencia 5 sobre F1 macro de validación) y ReduceLROnPlateau.
* Se guarda el checkpoint de la época con mejor F1 macro en validación.

Salidas:
  outputs/models/cnn_propia_best.pt
  outputs/metrics/cnn_propia_history.json, cnn_propia_arquitectura.csv
  outputs/logs/cnn_propia_config.json
  outputs/figures/05_curvas_cnn_propia.png

Uso:  python 04_entrenar_cnn.py
"""
import pandas as pd
import torch
from torch import nn

from src import config as C
from src.data import build_loaders, load_classes, load_norm_stats
from src.engine import fit, save_history
from src.models import PlantCNN, architecture_table, count_params
from src.plots import plot_history
from src.utils import Timer, environment_info, get_device, save_json, set_seed, start_log

NAME = "cnn_propia"


def main():
    start_log(f"04_entrenar_{NAME}", C.LOGS_DIR)
    set_seed(C.SEED)
    device = get_device()
    cfg = C.CNN_CFG
    classes = load_classes()
    mean, std = load_norm_stats()

    model = PlantCNN(len(classes), dropout=cfg["dropout"]).to(device)
    arch = architecture_table(model, (3, cfg["img_size"], cfg["img_size"]), device)
    pd.DataFrame(arch).to_csv(C.METRICS_DIR / f"{NAME}_arquitectura.csv", index=False)
    params = count_params(model)
    print(model)
    print(f"Parámetros: {params}")

    loaders = build_loaders(cfg["img_size"], cfg["batch_size"], mean, std)
    print(f"Lotes train: {len(loaders['train'])} | val: {len(loaders['val'])} | dispositivo: {device}")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)

    save_json({"modelo": NAME, "semilla": C.SEED, "config": cfg, "normalizacion": {"mean": mean, "std": std},
               "parametros": params, "perdida": "CrossEntropyLoss", "optimizador": "AdamW",
               "scheduler": "ReduceLROnPlateau(max F1 val, factor 0.5, patience 2)",
               "entorno": environment_info()}, C.LOGS_DIR / f"{NAME}_config.json")

    ckpt = C.MODELS_DIR / f"{NAME}_best.pt"
    with Timer() as t:
        history = fit(model, loaders, optimizer, device, cfg["epochs"], cfg["patience"], ckpt,
                      phase="desde cero", scheduler=scheduler, criterion=criterion,
                      extra_ckpt={"classes": classes, "img_size": cfg["img_size"], "mean": mean, "std": std})
    print(f"Tiempo total de entrenamiento: {t.elapsed / 60:.1f} min")
    save_history(history, C.METRICS_DIR / f"{NAME}_history.json")
    best = max(history, key=lambda h: h["val_f1_macro"])
    print(f"Mejor época: {best['epoch']} | val acc {best['val_acc']:.4f} | val F1 macro {best['val_f1_macro']:.4f}")
    save_json({"tiempo_min": round(t.elapsed / 60, 2), "mejor_epoca": best, "epocas_ejecutadas": len(history)},
              C.METRICS_DIR / f"{NAME}_entrenamiento.json")
    plot_history(history, "CNN propia (desde cero): curvas de entrenamiento", C.FIG_DIR / "05_curvas_cnn_propia.png")


if __name__ == "__main__":
    main()
