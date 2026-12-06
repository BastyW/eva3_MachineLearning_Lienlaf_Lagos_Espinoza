"""
Medición aislada de latencia y memoria de UNA variante (la invoca 09_comparar_variantes.py).

Cada variante corre en un proceso nuevo para que la memoria de una no contamine a
la otra. Para las variantes ONNX no se importa PyTorch: así se mide el costo real
del runtime que usaría el servicio.

Protocolo (src/config.py · BENCH_CFG): lote 1, mismos hilos de CPU, mismas imágenes
reales de prueba, `calentamiento` inferencias descartadas y `repeticiones` medidas.
Solo se cronometra la llamada al modelo; el preprocesamiento se mide aparte.

Uso: python -m src.bench_worker <torch|onnx> <ruta_modelo> <imagenes.npy> <salida.json>
"""
import json
import sys
import time

import numpy as np
import psutil


def rss_mb(proc):
    return proc.memory_info().rss / 2**20


def peak_mb(proc):
    mi = proc.memory_info()
    if hasattr(mi, "peak_wset"):                      # Windows
        return mi.peak_wset / 2**20
    import resource                                    # Linux / macOS
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main(kind, model_path, images_path, out_path):
    from src import config as C
    proc = psutil.Process()
    threads, warm, reps = (C.BENCH_CFG[k] for k in ("hilos_cpu", "calentamiento", "repeticiones"))
    imgs = np.load(images_path)
    mean, std = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
    from app.inference import normalize

    if kind == "torch":
        import torch
        torch.set_num_threads(threads)
        from src.models import build_mobilenet_v2
        rss_runtime = rss_mb(proc)
        ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
        model = build_mobilenet_v2(len(ckpt["classes"]), pretrained=False)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        runtime = f"PyTorch {torch.__version__}"

        def run(x):
            with torch.inference_mode():
                return model(torch.from_numpy(x)).numpy()
    else:
        import onnxruntime as ort
        from app.inference import make_session
        rss_runtime = rss_mb(proc)
        sess = make_session(model_path, threads)
        name = sess.get_inputs()[0].name
        runtime = f"ONNX Runtime {ort.__version__} (CPUExecutionProvider)"

        def run(x):
            return sess.run(None, {name: x})[0]
    rss_model = rss_mb(proc)

    times = []
    for i in range(warm + reps):
        x = normalize(imgs[i % len(imgs)][None], mean, std)
        t0 = time.perf_counter()
        run(x)
        dt = (time.perf_counter() - t0) * 1000
        if i >= warm:
            times.append(dt)
    res = {
        "runtime": runtime, "hilos": threads, "calentamiento": warm, "repeticiones": reps,
        "latencias_ms": times,
        "ram_runtime_mb": round(rss_runtime, 1),
        "ram_tras_carga_mb": round(rss_model, 1),
        "ram_tras_inferencia_mb": round(rss_mb(proc), 1),
        "ram_pico_mb": round(peak_mb(proc), 1),
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main(*sys.argv[1:5])
