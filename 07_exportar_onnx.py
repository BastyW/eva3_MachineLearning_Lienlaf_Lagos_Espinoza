"""
Paso 7 · Exportación a ONNX y verificación de consistencia (Etapa B).

1. Carga el checkpoint de la Evaluación 3 (MobileNetV2 + fine-tuning) en FP32.
2. Verifica que el preprocesamiento del servicio (NumPy + PIL) es idéntico al de
   torchvision usado en la Evaluación 3.
3. Exporta a ONNX (opset 17, lote dinámico) y valida el grafo con onnx.checker.
4. Compara PyTorch y ONNX Runtime sobre TODO el conjunto de prueba: diferencia de
   logits y probabilidades, y coincidencia de la clase predicha.

Salidas: outputs/optimizacion/mobilenetv2_fp32.onnx
         outputs/optimizacion/consistencia_onnx.json
Uso:     python 07_exportar_onnx.py
"""
import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

from app.inference import make_session, normalize, resize_rgb, softmax
from src import config as C
from src.data import build_transforms, load_split
from src.produccion import cached_split, load_source_model, ort_runner, predict_logits, quality_metrics, torch_runner
from src.utils import environment_info, save_json, set_seed, start_log

ONNX_FP32 = C.OPT_DIR / "mobilenetv2_fp32.onnx"


def check_preprocessing(ckpt, n=200) -> float:
    """Diferencia máxima entre la transformación de torchvision y la del servicio."""
    tf = build_transforms(ckpt["img_size"], ckpt["mean"], ckpt["std"], train=False)
    worst = 0.0
    for p in load_split("test")["path"].sample(n=n, random_state=C.SEED):
        with Image.open(C.IMAGES_DIR / p) as im:
            a = tf(im.convert("RGB")).numpy()
            b = normalize(resize_rgb(im, ckpt["img_size"])[None], ckpt["mean"], ckpt["std"])[0]
        worst = max(worst, float(np.abs(a - b).max()))
    return worst


def main():
    start_log("07_exportar_onnx", C.LOGS_DIR)
    set_seed(C.SEED)
    torch.set_num_threads(C.BENCH_CFG["hilos_cpu"])
    model, ckpt = load_source_model("cpu")
    size = ckpt["img_size"]

    diff_pre = check_preprocessing(ckpt)
    print(f"Preprocesamiento servicio vs torchvision (200 imágenes): diferencia máxima = {diff_pre:.2e}")

    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model, (dummy,), str(ONNX_FP32), dynamo=False, opset_version=C.OPT_CFG["opset"],
        input_names=["imagen"], output_names=["logits"],
        dynamic_axes={"imagen": {0: "lote"}, "logits": {0: "lote"}}, do_constant_folding=True,
    )
    m = onnx.load(str(ONNX_FP32))
    onnx.checker.check_model(m)
    io = {
        "entrada": {"nombre": m.graph.input[0].name, "forma": ["lote", 3, size, size], "tipo": "float32"},
        "salida": {"nombre": m.graph.output[0].name, "forma": ["lote", len(ckpt["classes"])], "tipo": "float32 (logits)"},
    }
    print(f"ONNX exportado: {ONNX_FP32.name} ({ONNX_FP32.stat().st_size / 1e6:.2f} MB), opset {C.OPT_CFG['opset']}")
    print(f"Entrada {io['entrada']} | Salida {io['salida']}")

    # --- Consistencia en todo el conjunto de prueba ---------------------------
    imgs, y, _ = cached_split("test", size)
    bs = C.BENCH_CFG["lote_calidad"]
    lt = predict_logits(torch_runner(model), imgs, ckpt["mean"], ckpt["std"], bs)
    lo = predict_logits(ort_runner(make_session(ONNX_FP32, C.BENCH_CFG["hilos_cpu"])), imgs, ckpt["mean"], ckpt["std"], bs)
    pt, po = softmax(lt), softmax(lo)
    res = {
        "imagenes": int(len(y)),
        "preprocesamiento_diferencia_max": diff_pre,
        "logits_diferencia_max": float(np.abs(lt - lo).max()),
        "logits_diferencia_media": float(np.abs(lt - lo).mean()),
        "probabilidad_diferencia_max": float(np.abs(pt - po).max()),
        "clase_predicha_coincide_pct": round(100 * float((lt.argmax(1) == lo.argmax(1)).mean()), 4),
        "imagenes_con_prediccion_distinta": int((lt.argmax(1) != lo.argmax(1)).sum()),
        "metricas_pytorch_fp32": quality_metrics(y, lt.argmax(1), ckpt["classes"]),
        "metricas_onnx_fp32": quality_metrics(y, lo.argmax(1), ckpt["classes"]),
        "io": io,
        "versiones": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__,
                      "opset": C.OPT_CFG["opset"]},
        "entorno": environment_info(),
    }
    save_json(res, C.OPT_DIR / "consistencia_onnx.json")
    for k in ("logits_diferencia_max", "logits_diferencia_media", "probabilidad_diferencia_max",
              "clase_predicha_coincide_pct", "imagenes_con_prediccion_distinta"):
        print(f"{k}: {res[k]}")
    print("PyTorch FP32:", res["metricas_pytorch_fp32"])
    print("ONNX FP32:   ", res["metricas_onnx_fp32"])
    assert res["imagenes_con_prediccion_distinta"] == 0 or res["clase_predicha_coincide_pct"] > 99.9, \
        "ONNX no es consistente con PyTorch"


if __name__ == "__main__":
    main()
