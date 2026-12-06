"""
Paso 8 · Optimización: cuantización y poda (Etapa B).

Regla anti-fuga: todos los ajustes usan ENTRENAMIENTO o VALIDACIÓN. El conjunto
de prueba solo se usa en 09_comparar_variantes.py.

Variantes generadas en outputs/optimizacion/:
  mobilenetv2_int8_dinamica.onnx   pesos INT8, activaciones cuantizadas en tiempo de ejecución
  mobilenetv2_int8_estatica.onnx   pesos y activaciones INT8 (QDQ, por canal), calibrada con
                                   imágenes de entrenamiento; el método de calibración
                                   (MinMax o Percentile) se elige con validación
  mobilenetv2_poda50_ft.onnx       50 % de los pesos en cero (poda global L1 no estructurada)
                                   + 2 épocas de ajuste fino en entrenamiento
Registro: outputs/optimizacion/optimizacion.json, poda_barrido.csv
Uso:      python 08_optimizar_modelos.py
"""
import copy
import gzip
import shutil

import numpy as np
import onnx
import pandas as pd
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                      quantize_dynamic, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import f1_score
from torch import nn
from torch.nn.utils import prune

from app.inference import make_session, normalize
from src import config as C
from src.data import build_loaders
from src.engine import evaluate, fit
from src.produccion import cached_split, load_source_model, ort_runner, predict_logits
from src.utils import get_device, save_json, set_seed, start_log

ONNX_FP32 = C.OPT_DIR / "mobilenetv2_fp32.onnx"
OUT = {
    "dinamica": C.OPT_DIR / "mobilenetv2_int8_dinamica.onnx",
    "estatica": C.OPT_DIR / "mobilenetv2_int8_estatica.onnx",
    "poda": C.OPT_DIR / "mobilenetv2_poda50_ft.onnx",
}


class TrainCalibration(CalibrationDataReader):
    """Entrega imágenes de ENTRENAMIENTO (sin aumento) de a una para calibrar rangos."""

    def __init__(self, imgs, mean, std, input_name):
        self.imgs, self.mean, self.std, self.name, self.i = imgs, mean, std, input_name, 0

    def get_next(self):
        if self.i >= len(self.imgs):
            return None
        x = normalize(np.asarray(self.imgs[self.i:self.i + 1]), self.mean, self.std)
        self.i += 1
        return {self.name: x}

    def rewind(self):
        self.i = 0


def val_f1(path, imgs_val, y_val, mean, std):
    sess = make_session(path, C.BENCH_CFG["hilos_cpu"])
    yp = predict_logits(ort_runner(sess), imgs_val, mean, std, C.BENCH_CFG["lote_calidad"]).argmax(1)
    return round(float(f1_score(y_val, yp, average="macro")), 4), round(float((yp == y_val).mean()), 4)


def quantize(ckpt, imgs_val, y_val, log):
    mean, std = ckpt["mean"], ckpt["std"]
    # --- INT8 dinámica ---------------------------------------------------------
    try:
        quantize_dynamic(str(ONNX_FP32), str(OUT["dinamica"]), weight_type=QuantType.QInt8)
        f1, acc = val_f1(OUT["dinamica"], imgs_val, y_val, mean, std)
        log["int8_dinamica"] = {"estado": "ok", "val_f1_macro": f1, "val_accuracy": acc}
    except Exception as e:  # se documenta la incompatibilidad en lugar de ocultarla
        log["int8_dinamica"] = {"estado": "fallo", "error": f"{type(e).__name__}: {e}"}
    print("INT8 dinámica:", log["int8_dinamica"])

    # --- INT8 estática (QDQ) ----------------------------------------------------
    pre = C.OPT_DIR / "_fp32_preprocesado.onnx"
    quant_pre_process(str(ONNX_FP32), str(pre))
    imgs_cal, _, df_cal = cached_split("train", ckpt["img_size"], n=C.OPT_CFG["calibracion_imagenes"])
    name = onnx.load(str(pre)).graph.input[0].name
    candidatos = {}
    for metodo in (CalibrationMethod.MinMax, CalibrationMethod.Percentile):
        out = C.OPT_DIR / f"_int8_estatica_{metodo.name}.onnx"
        quantize_static(str(pre), str(out), TrainCalibration(imgs_cal, mean, std, name),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                        calibrate_method=metodo)
        f1, acc = val_f1(out, imgs_val, y_val, mean, std)
        candidatos[metodo.name] = {"archivo": out, "val_f1_macro": f1, "val_accuracy": acc}
        print(f"INT8 estática · calibración {metodo.name}: val F1 {f1} · acc {acc}")
    best = max(candidatos, key=lambda k: candidatos[k]["val_f1_macro"])
    shutil.copy(candidatos[best]["archivo"], OUT["estatica"])
    for c in candidatos.values():
        c["archivo"].unlink()
        c.pop("archivo")
    pre.unlink()
    log["int8_estatica"] = {"estado": "ok", "formato": "QDQ", "por_canal": True,
                            "activaciones": "QUInt8", "pesos": "QInt8",
                            "calibracion_imagenes_entrenamiento": int(len(df_cal)),
                            "calibracion_candidatos_val": candidatos, "calibracion_elegida": best}


def prunable(model):
    return [(m, "weight") for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def sparsity(model):
    ws = [m.weight for m, _ in prunable(model)]
    return float(sum((w == 0).sum().item() for w in ws) / sum(w.numel() for w in ws))


def prune_model(base, amount):
    m = copy.deepcopy(base)
    prune.global_unstructured(prunable(m), pruning_method=prune.L1Unstructured, amount=amount)
    return m


def pruning(ckpt, base, log):
    device = get_device()
    loaders = build_loaders(ckpt["img_size"], C.TL_CFG["batch_size"], ckpt["mean"], ckpt["std"])
    crit = nn.CrossEntropyLoss()
    rows = [{"poda": 0.0, **{k: round(v, 4) for k, v in evaluate(base.to(device), loaders["val"], crit, device).items()},
             "ajuste_fino": False}]
    for a in C.OPT_CFG["poda_barrido"]:
        r = evaluate(prune_model(base, a).to(device), loaders["val"], crit, device)
        rows.append({"poda": a, **{k: round(v, 4) for k, v in r.items()}, "ajuste_fino": False})
        print(f"Poda {a:.0%} sin ajuste: val F1 {r['f1_macro']:.4f} · acc {r['acc']:.4f}")

    # Variante final: poda + ajuste fino breve (máscaras fijas: los pesos podados siguen en cero)
    a = C.OPT_CFG["poda_final"]
    model = prune_model(base, a).to(device)
    for p in model.parameters():
        p.requires_grad = True
    opt = torch.optim.AdamW(model.parameters(), lr=C.OPT_CFG["poda_ft_lr"], weight_decay=C.TL_CFG["weight_decay"])
    ckpt_path = C.OPT_DIR / "_poda_ft.pt"
    hist = fit(model, loaders, opt, device, C.OPT_CFG["poda_ft_epocas"], patience=99, ckpt_path=ckpt_path,
               phase=f"poda{int(a * 100)}-ft")
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=False)["state_dict"])
    best = max(hist, key=lambda h: h["val_f1_macro"])
    rows.append({"poda": a, "loss": round(best["val_loss"], 4), "acc": round(best["val_acc"], 4),
                 "f1_macro": round(best["val_f1_macro"], 4), "ajuste_fino": True})
    for m, n in prunable(model):
        prune.remove(m, n)
    model = model.cpu().eval()
    ckpt_path.unlink()
    torch.save({"state_dict": model.state_dict(), "poda": a, "classes": ckpt["classes"],
                "img_size": ckpt["img_size"], "mean": ckpt["mean"], "std": ckpt["std"]},
               C.OPT_DIR / "mobilenetv2_poda50_ft.pt")
    torch.onnx.export(model, (torch.randn(1, 3, ckpt["img_size"], ckpt["img_size"]),), str(OUT["poda"]),
                      dynamo=False, opset_version=C.OPT_CFG["opset"], input_names=["imagen"],
                      output_names=["logits"], dynamic_axes={"imagen": {0: "lote"}, "logits": {0: "lote"}})
    pd.DataFrame(rows).to_csv(C.OPT_DIR / "poda_barrido.csv", index=False)
    log["poda"] = {"metodo": "global L1 no estructurada sobre Conv2d y Linear", "proporcion": a,
                   "dispersion_real": round(sparsity(model), 4), "ajuste_fino_epocas": C.OPT_CFG["poda_ft_epocas"],
                   "ajuste_fino_lr": C.OPT_CFG["poda_ft_lr"], "barrido_val": rows}
    print("Poda final:", {k: v for k, v in log["poda"].items() if k != "barrido_val"})


def gzip_mb(path):
    return round(len(gzip.compress(path.read_bytes(), compresslevel=9)) / 1e6, 2)


def main():
    start_log("08_optimizar_modelos", C.LOGS_DIR)
    set_seed(C.SEED)
    torch.set_num_threads(C.BENCH_CFG["hilos_cpu"])
    base, ckpt = load_source_model("cpu")
    imgs_val, y_val, _ = cached_split("val", ckpt["img_size"], n=C.OPT_CFG["seleccion_val_imagenes"])
    log = {"fp32_val_f1_macro": val_f1(ONNX_FP32, imgs_val, y_val, ckpt["mean"], ckpt["std"])[0]}
    print("ONNX FP32 en la muestra de validación: F1", log["fp32_val_f1_macro"])
    quantize(ckpt, imgs_val, y_val, log)
    pruning(ckpt, base, log)
    log["tamanos_mb"] = {p.name: {"archivo": round(p.stat().st_size / 1e6, 2), "gzip": gzip_mb(p)}
                         for p in [ONNX_FP32, *OUT.values()] if p.exists()}
    print("Tamaños (MB):", log["tamanos_mb"])
    save_json(log, C.OPT_DIR / "optimizacion.json")


if __name__ == "__main__":
    main()
