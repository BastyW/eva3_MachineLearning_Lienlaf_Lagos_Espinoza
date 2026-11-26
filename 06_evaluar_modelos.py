"""
Paso 6 · Evaluación final y comparación sobre el MISMO conjunto de prueba (Etapa E).

El conjunto de prueba se usa por primera y única vez aquí, con los checkpoints ya
seleccionados por validación. No se ajusta nada a partir de estos resultados.

Salidas (outputs/metrics y outputs/figures):
  comparacion_modelos.csv / .md          tabla CNN propia vs MobileNetV2 fine-tuning
  reporte_por_clase_<modelo>.csv          precision, recall, F1 y soporte por clase
  confusiones_frecuentes_<modelo>.csv     pares de clases más confundidos
  predicciones_test.csv                   predicción y confianza de ambos modelos por imagen
  criterios_exito.json                    verificación de los criterios definidos en config.py
  07/08_matriz_confusion_*.png, 09_f1_por_clase.png, 10/11_predicciones_*.png

Uso:  python 06_evaluar_modelos.py
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from src import config as C
from src.data import (PlantVillageDataset, build_transforms, is_healthy, load_classes, load_split,
                      make_loader, pretty_class)
from src.engine import predict
from src.models import PlantCNN, build_mobilenet_v2, count_params
from src.plots import C_CNN, C_ERR, C_OK, C_TL, INK2, plot_confusion, save
from src.utils import environment_info, get_device, save_json, set_seed, start_log

MODELS = {
    "cnn_propia": {"titulo": "CNN propia (desde cero)", "color": C_CNN,
                   "build": lambda n: PlantCNN(n, dropout=C.CNN_CFG["dropout"])},
    "mobilenetv2_ft": {"titulo": "MobileNetV2 + fine-tuning", "color": C_TL,
                       "build": lambda n: build_mobilenet_v2(n, dropout=C.TL_CFG["dropout"], pretrained=False)},
}


def load_model(name, n_classes, device):
    ckpt = torch.load(C.MODELS_DIR / f"{name}_best.pt", map_location=device, weights_only=False)
    model = MODELS[name]["build"](n_classes).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


@torch.no_grad()
def benchmark(model, img_size, device):
    """Velocidad de inferencia: rendimiento en GPU (lote 128) y latencia en CPU (lote 1)."""
    res = {}
    if device.type == "cuda":
        x = torch.randn(128, 3, img_size, img_size, device=device)
        for _ in range(5):
            model(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            model(x)
        torch.cuda.synchronize()
        res["gpu_img_por_s"] = round(20 * 128 / (time.perf_counter() - t0))
    m_cpu = model.to("cpu")
    x = torch.randn(1, 3, img_size, img_size)
    for _ in range(5):
        m_cpu(x)
    t0 = time.perf_counter()
    for _ in range(50):
        m_cpu(x)
    res["cpu_ms_por_img"] = round(1000 * (time.perf_counter() - t0) / 50, 2)
    model.to(device)
    return res


def top_confusions(cm, classes, k=10):
    rows = []
    for i in range(len(classes)):
        for j in range(len(classes)):
            if i != j and cm[i, j] > 0:
                rows.append({"clase_real": classes[i], "clase_predicha": classes[j], "imagenes": int(cm[i, j]),
                             "pct_de_la_clase_real": round(100 * cm[i, j] / cm[i].sum(), 2),
                             "mismo_cultivo": classes[i].split("___")[0] == classes[j].split("___")[0]})
    return pd.DataFrame(rows).sort_values("imagenes", ascending=False).head(k)


def plot_predictions(ds, df_pred, name, titulo, path, rng, n_ok=6, n_err=6):
    """Muestra predicciones del conjunto de prueba: n_ok aciertos y n_err errores."""
    ok = df_pred.index[df_pred[f"{name}_correcta"]].to_numpy()
    err = df_pred.index[~df_pred[f"{name}_correcta"]].to_numpy()
    sel = list(rng.choice(ok, min(n_ok, len(ok)), replace=False)) + \
        list(rng.choice(err, min(n_err, len(err)), replace=False))
    cols = 6
    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 4.3 * rows))
    for ax in np.atleast_1d(axes).flat:
        ax.axis("off")
    for ax, i in zip(np.atleast_1d(axes).flat, sel):
        r = df_pred.loc[i]
        good = bool(r[f"{name}_correcta"])
        ax.imshow(ds.load_image(int(i)))
        ax.set_title(f"{'ACIERTO' if good else 'ERROR'} · conf. {r[f'{name}_conf']:.0%}\n"
                     f"Real: {pretty_class(r['label'])}\nPred: {pretty_class(r[f'{name}_pred'])}",
                     fontsize=7.5, fontweight="normal", color=C_OK if good else C_ERR, loc="left")
    fig.suptitle(f"{titulo}: predicciones en el conjunto de prueba (6 aciertos y 6 errores al azar)",
                 fontweight="bold")
    fig.tight_layout()
    save(fig, path)
    return sel


def main():
    start_log("06_evaluar_modelos", C.LOGS_DIR)
    set_seed(C.SEED)
    device = get_device()
    classes = load_classes()
    test_df = load_split("test").reset_index(drop=True)
    print(f"Conjunto de prueba: {len(test_df)} imágenes (no usado en entrenamiento ni selección)")
    healthy = np.array([is_healthy(c) for c in classes])

    df_pred = test_df[["path", "label", "label_idx"]].copy()
    comp, per_class_f1 = [], {}
    for name, meta in MODELS.items():
        model, ckpt = load_model(name, len(classes), device)
        loader = make_loader(test_df, build_transforms(ckpt["img_size"], ckpt["mean"], ckpt["std"], train=False),
                             batch_size=128, shuffle=False)
        r = predict(model, loader, device)
        y, yp, prob = r["y_true"], r["y_pred"], r["y_prob"]
        df_pred[f"{name}_pred"] = [classes[i] for i in yp]
        df_pred[f"{name}_conf"] = prob.max(1).round(4)
        df_pred[f"{name}_correcta"] = yp == y

        p, rc, f1, _ = precision_recall_fscore_support(y, yp, average="macro", zero_division=0)
        pw, rw, f1w, _ = precision_recall_fscore_support(y, yp, average="weighted", zero_division=0)
        # Tarea de negocio derivada: ¿la hoja está enferma? (positivo = enferma)
        yb, ypb = ~healthy[y], ~healthy[yp]
        bp, br, bf1, _ = precision_recall_fscore_support(yb, ypb, average="binary", zero_division=0)

        rep = pd.DataFrame(classification_report(y, yp, labels=range(len(classes)), target_names=classes,
                                                 output_dict=True, zero_division=0)).T
        rep.iloc[:len(classes)].round(4).to_csv(C.METRICS_DIR / f"reporte_por_clase_{name}.csv")
        per_class_f1[name] = rep.iloc[:len(classes)]["f1-score"].to_numpy()
        recall_c = rep.iloc[:len(classes)]["recall"]

        cm = confusion_matrix(y, yp, labels=range(len(classes)))
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(C.METRICS_DIR / f"matriz_confusion_{name}.csv")
        tc = top_confusions(cm, classes)
        tc.to_csv(C.METRICS_DIR / f"confusiones_frecuentes_{name}.csv", index=False)
        print(f"\n== {meta['titulo']} ==\nConfusiones más frecuentes:\n{tc.to_string(index=False)}")

        idx = {"cnn_propia": "07", "mobilenetv2_ft": "08"}[name]
        plot_confusion(cm, [pretty_class(c) for c in classes], f"Matriz de confusión normalizada · {meta['titulo']}",
                       C.FIG_DIR / f"{idx}_matriz_confusion_{name}.png")

        size_mb = (C.MODELS_DIR / f"{name}_best.pt").stat().st_size / 1e6
        bench = benchmark(model, ckpt["img_size"], device)
        comp.append({
            "modelo": meta["titulo"], "resolucion": f"{ckpt['img_size']}x{ckpt['img_size']}",
            "parametros": count_params(model)["total"], "tamano_mb": round(size_mb, 1),
            "epoca_seleccionada": ckpt["epoch"], "val_f1_macro": round(ckpt["val"]["f1_macro"], 4),
            "test_accuracy": round(accuracy_score(y, yp), 4),
            "test_precision_macro": round(p, 4), "test_recall_macro": round(rc, 4), "test_f1_macro": round(f1, 4),
            "test_f1_weighted": round(f1w, 4),
            "recall_minimo_clase": round(recall_c.min(), 4), "clase_recall_minimo": recall_c.idxmin(),
            "errores": int((yp != y).sum()),
            "sana_vs_enferma_recall": round(br, 4), "sana_vs_enferma_precision": round(bp, 4),
            **bench,
        })

    comp_df = pd.DataFrame(comp)
    comp_df.to_csv(C.METRICS_DIR / "comparacion_modelos.csv", index=False)
    (C.METRICS_DIR / "comparacion_modelos.md").write_text(comp_df.set_index("modelo").T.to_markdown(), encoding="utf-8")
    df_pred.to_csv(C.METRICS_DIR / "predicciones_test.csv", index=False)
    print("\n== Comparación ==\n" + comp_df.set_index("modelo").T.to_string())

    # ---- Criterios de éxito -------------------------------------------------
    sc = C.SUCCESS_CRITERIA
    crit = {}
    for row in comp:
        crit[row["modelo"]] = {
            f"F1 macro >= {sc['f1_macro_min']}": bool(row["test_f1_macro"] >= sc["f1_macro_min"]),
            f"recall mínimo por clase >= {sc['recall_min_per_class']}":
                bool(row["recall_minimo_clase"] >= sc["recall_min_per_class"]),
            f"recall sana-vs-enferma >= {sc['healthy_vs_disease_recall_min']}":
                bool(row["sana_vs_enferma_recall"] >= sc["healthy_vs_disease_recall_min"]),
        }
    save_json(crit, C.METRICS_DIR / "criterios_exito.json")
    print("\nCriterios de éxito:", crit)

    # ---- F1 por clase: comparación -----------------------------------------
    order = np.argsort(per_class_f1["cnn_propia"])  # de peor a mejor según la CNN propia
    fig, ax = plt.subplots(figsize=(8, 11))
    ys = np.arange(len(classes))
    for name, meta in MODELS.items():
        ax.scatter(per_class_f1[name][order], ys, color=meta["color"], s=36, label=meta["titulo"], zorder=3)
    for k, i in enumerate(order):
        ax.plot([per_class_f1["cnn_propia"][i], per_class_f1["mobilenetv2_ft"][i]], [k, k], color="#c3c2b7", lw=1, zorder=2)
    ax.set_yticks(ys, [pretty_class(classes[i]) for i in order], fontsize=7.5)
    ax.set_xlabel("F1 en el conjunto de prueba")
    ax.set_title("F1 por clase: CNN propia vs MobileNetV2")
    ax.legend(loc="lower left")
    ax.grid(axis="y", visible=False)
    save(fig, C.FIG_DIR / "09_f1_por_clase.png")

    # ---- Predicciones de ejemplo -------------------------------------------
    ds = PlantVillageDataset(test_df)
    rng = np.random.default_rng(C.SEED)
    for name, meta in MODELS.items():
        idx = {"cnn_propia": "10", "mobilenetv2_ft": "11"}[name]
        sel = plot_predictions(ds, df_pred, name, meta["titulo"], C.FIG_DIR / f"{idx}_predicciones_{name}.png", rng)
        df_pred.loc[sel, ["path", "label", f"{name}_pred", f"{name}_conf", f"{name}_correcta"]] \
            .to_csv(C.METRICS_DIR / f"predicciones_mostradas_{name}.csv")

    save_json({"entorno": environment_info(), "test_imagenes": len(test_df)}, C.LOGS_DIR / "06_evaluacion_config.json")


if __name__ == "__main__":
    main()
