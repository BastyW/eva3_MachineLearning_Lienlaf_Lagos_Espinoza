"""
Paso 5 · Transferencia de aprendizaje + fine-tuning con MobileNetV2 (Etapa D, criterio 3.1.4).

Modelo base: MobileNetV2 preentrenada en ImageNet-1k (pesos IMAGENET1K_V2 de torchvision).
Ajuste de entrada: las imágenes de 256x256 se reducen a 224x224 (resolución con
que se preentrenó la red) y se normalizan con media/desv. de ImageNet, que es la
distribución que esperan los pesos.

Fase 1 (extractor congelado): solo se entrena la cabeza nueva (Dropout + Linear 1280->38)
        con lr 1e-3. BatchNorm del extractor en modo eval.
Fase 2 (fine-tuning): se descongelan features[14:] (últimos bloques invertidos + conv
        final) y se entrena todo lo descongelado con lr 1e-4 (10x menor) para no
        destruir lo aprendido en ImageNet. Early stopping + ReduceLROnPlateau.

Salidas:
  outputs/models/mobilenetv2_ft_best.pt     (mejor checkpoint global según F1 macro val)
  outputs/metrics/mobilenetv2_ft_history.json
  outputs/logs/mobilenetv2_ft_config.json
  outputs/figures/06_curvas_mobilenetv2.png

Uso:  python 05_entrenar_transfer.py
"""
import pandas as pd
import torch
from torch import nn

from src import config as C
from src.data import build_loaders, load_classes
from src.engine import fit, save_history
from src.models import (architecture_table, build_mobilenet_v2, count_params, freeze_backbone,
                        set_frozen_bn_eval, unfreeze_from)
from src.plots import plot_history
from src.utils import Timer, environment_info, get_device, save_json, set_seed, start_log

NAME = "mobilenetv2_ft"


def main():
    start_log(f"05_entrenar_{NAME}", C.LOGS_DIR)
    set_seed(C.SEED)
    device = get_device()
    cfg = C.TL_CFG
    classes = load_classes()
    mean, std = C.IMAGENET_MEAN, C.IMAGENET_STD

    model = build_mobilenet_v2(len(classes), dropout=cfg["dropout"]).to(device)
    pd.DataFrame(architecture_table(model, (3, cfg["img_size"], cfg["img_size"]), device)) \
        .to_csv(C.METRICS_DIR / f"{NAME}_arquitectura.csv", index=False)
    loaders = build_loaders(cfg["img_size"], cfg["batch_size"], mean, std)
    criterion = nn.CrossEntropyLoss()
    ckpt = C.MODELS_DIR / f"{NAME}_best.pt"
    extra = {"classes": classes, "img_size": cfg["img_size"], "mean": mean, "std": std}

    # ---------------- Fase 1: extractor congelado ----------------
    freeze_backbone(model)
    p1 = count_params(model)
    print(f"Fase 1 · parámetros {p1}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["frozen_lr"], weight_decay=cfg["weight_decay"])
    with Timer() as t1:
        history = fit(model, loaders, opt, device, cfg["frozen_epochs"], cfg["patience"], ckpt,
                      phase="congelado", criterion=criterion, train_mode_fn=set_frozen_bn_eval,
                      extra_ckpt=extra)
    n_phase1 = len(history)

    # ---------------- Fase 2: fine-tuning ----------------
    # Se parte del mejor estado de la fase 1.
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False)["state_dict"])
    unfreeze_from(model, cfg["ft_unfreeze_from"])
    for p in model.classifier.parameters():
        p.requires_grad = True
    p2 = count_params(model)
    print(f"Fase 2 · se descongela features[{cfg['ft_unfreeze_from']}:] · parámetros {p2}")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=cfg["ft_lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    # El early stopping/checkpoint de la fase 2 compite con el mejor de la fase 1:
    # solo se sobrescribe el archivo si el F1 de validación supera al ya guardado.
    best_p1 = max(h["val_f1_macro"] for h in history)
    ckpt_ft = C.MODELS_DIR / f"{NAME}_fase2_tmp.pt"
    with Timer() as t2:
        history = fit(model, loaders, opt, device, cfg["ft_epochs"], cfg["patience"], ckpt_ft,
                      history=history, phase="fine-tuning", scheduler=sched, criterion=criterion,
                      train_mode_fn=set_frozen_bn_eval, extra_ckpt=extra)
    best_p2 = max(h["val_f1_macro"] for h in history[n_phase1:])
    if best_p2 > best_p1:
        ckpt_ft.replace(ckpt)
        print("El fine-tuning mejoró la validación: se conserva el checkpoint de la fase 2.")
    else:
        ckpt_ft.unlink(missing_ok=True)
        print("El fine-tuning no superó a la fase 1: se conserva el checkpoint de la fase 1.")

    save_history(history, C.METRICS_DIR / f"{NAME}_history.json")
    best = max(history, key=lambda h: h["val_f1_macro"])
    print(f"Mejor época global: {best['epoch']} ({best['phase']}) | val acc {best['val_acc']:.4f} "
          f"| val F1 macro {best['val_f1_macro']:.4f}")
    print(f"Tiempo: fase 1 {t1.elapsed / 60:.1f} min | fase 2 {t2.elapsed / 60:.1f} min")

    save_json({"modelo": NAME, "base": "torchvision mobilenet_v2 IMAGENET1K_V2", "semilla": C.SEED,
               "config": cfg, "normalizacion": "ImageNet", "parametros_fase1": p1, "parametros_fase2": p2,
               "perdida": "CrossEntropyLoss", "optimizador": "AdamW",
               "scheduler_fase2": "ReduceLROnPlateau(max F1 val, factor 0.5, patience 1)",
               "entorno": environment_info()}, C.LOGS_DIR / f"{NAME}_config.json")
    save_json({"tiempo_fase1_min": round(t1.elapsed / 60, 2), "tiempo_fase2_min": round(t2.elapsed / 60, 2),
               "epocas_fase1": n_phase1, "epocas_fase2": len(history) - n_phase1, "mejor_epoca": best},
              C.METRICS_DIR / f"{NAME}_entrenamiento.json")
    plot_history(history, "MobileNetV2: extractor congelado + fine-tuning",
                 C.FIG_DIR / "06_curvas_mobilenetv2.png", phase_boundary=n_phase1)


if __name__ == "__main__":
    main()
