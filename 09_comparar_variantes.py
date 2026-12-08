"""
Paso 9 · Comparación de variantes y selección del artefacto de producción (Etapa B).

Para el modelo original (PyTorch FP32) y cada variante ONNX mide, bajo las mismas
condiciones (src/config.py · BENCH_CFG):
  * calidad en el conjunto de prueba COMPLETO de la Evaluación 3 (accuracy, F1 macro,
    recall mínimo por clase, recall sana vs. enferma) y coincidencia con el original;
  * tamaño del archivo (MB y comprimido con gzip);
  * latencia del modelo con lote 1 (media, p50, p95, p99), en 3 rondas alternadas;
  * memoria RAM del proceso (al cargar, tras inferir y pico).
Luego aplica la regla de selección definida en PROD_REQ.

Salidas: outputs/optimizacion/comparacion_variantes.csv / .md, seleccion.json,
         latencias_ms.csv, entorno_benchmark.json
         outputs/figures/12_comparacion_variantes.png, 13_latencias_variantes.png
Uso:     python 09_comparar_variantes.py
"""
import gzip
import json
import platform
import subprocess
import sys
import time
from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import psutil
import torch
from PIL import Image

from app.inference import make_session, normalize, resize_rgb, softmax
from src import config as C
from src.plots import AXIS, C_CNN, C_ERR, C_OK, C_TL, INK2, MUTED, save
from src.produccion import cached_split, load_source_model, ort_runner, predict_logits, quality_metrics, torch_runner
from src.utils import environment_info, save_json, set_seed, start_log

VARIANTES = [
    {"id": "pytorch_fp32", "nombre": "PyTorch FP32 (original)", "tipo": "torch", "ruta": C.PROD_SOURCE_CKPT},
    {"id": "onnx_fp32", "nombre": "ONNX FP32", "tipo": "onnx", "ruta": C.OPT_DIR / "mobilenetv2_fp32.onnx"},
    {"id": "onnx_int8_dinamica", "nombre": "ONNX INT8 dinámica", "tipo": "onnx",
     "ruta": C.OPT_DIR / "mobilenetv2_int8_dinamica.onnx"},
    {"id": "onnx_int8_estatica", "nombre": "ONNX INT8 estática", "tipo": "onnx",
     "ruta": C.OPT_DIR / "mobilenetv2_int8_estatica.onnx"},
    {"id": "onnx_poda50_ft", "nombre": "ONNX poda 50 % + ajuste", "tipo": "onnx",
     "ruta": C.OPT_DIR / "mobilenetv2_poda50_ft.onnx"},
]
RONDAS = 3


def preprocessing_latency(df, size, mean, std, n=300):
    """Costo del preprocesamiento del servicio (decodificar JPEG + redimensionar + normalizar)."""
    times = []
    for p in df["path"].iloc[:n]:
        data = (C.IMAGES_DIR / p).read_bytes()
        t0 = time.perf_counter()
        with Image.open(BytesIO(data)) as im:
            normalize(resize_rgb(im, size)[None], mean, std)
        times.append((time.perf_counter() - t0) * 1000)
    t = np.array(times)
    return {"media_ms": round(float(t.mean()), 2), "p95_ms": round(float(np.percentile(t, 95)), 2), "imagenes": n}


def bench_subprocess(v, imgs_path):
    out = C.OPT_DIR / f"_bench_{v['id']}.json"
    subprocess.run([sys.executable, "-m", "src.bench_worker", v["tipo"], str(v["ruta"]), str(imgs_path), str(out)],
                   check=True, cwd=C.ROOT)
    r = json.loads(out.read_text(encoding="utf-8"))
    out.unlink()
    return r


def select(df):
    """Regla de selección fijada antes de medir (PROD_REQ): entre las variantes que cumplen
    calidad, latencia y memoria, la de menor latencia p95; si dos están a menos de 5 %,
    gana la de menor tamaño."""
    R, base = C.PROD_REQ, df.loc[df.id == "pytorch_fp32"].iloc[0]
    checks = {}
    for _, r in df.iterrows():
        checks[r.id] = {
            f"F1 macro >= {R['f1_macro_min']}": bool(r.f1_macro >= R["f1_macro_min"]),
            f"caída de F1 <= {R['perdida_f1_max']}": bool(base.f1_macro - r.f1_macro <= R["perdida_f1_max"]),
            f"recall sana/enferma >= {R['recall_sana_enferma_min']}": bool(r.recall_sana_enferma >= R["recall_sana_enferma_min"]),
            f"recall mínimo por clase >= {R['recall_min_clase']}": bool(r.recall_min_clase >= R["recall_min_clase"]),
            f"latencia p95 <= {R['latencia_p95_modelo_ms']} ms": bool(r.lat_p95_ms <= R["latencia_p95_modelo_ms"]),
            f"RAM pico <= {R['ram_max_mb']} MB": bool(r.ram_pico_mb <= R["ram_max_mb"]),
        }
    ok = df[[all(checks[i].values()) for i in df.id]].sort_values("lat_p95_ms")
    if ok.empty:
        return None, checks
    best = ok.iloc[0]
    close = ok[ok.lat_p95_ms <= best.lat_p95_ms * 1.05]
    return close.sort_values("tamano_mb").iloc[0].id, checks


def plot(df, lat):
    colors = {"pytorch_fp32": MUTED, "onnx_fp32": C_CNN, "onnx_int8_dinamica": "#9b6fd0",
              "onnx_int8_estatica": C_TL, "onnx_poda50_ft": "#1baf7a"}
    names = df.nombre.tolist()
    col = [colors[i] for i in df.id]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes = axes.ravel()
    specs = [("tamano_mb", "Tamaño del archivo (MB)", "{:.1f}"), ("lat_media_ms", "Latencia media, lote 1 (ms)", "{:.1f}"),
             ("ram_pico_mb", "RAM pico del proceso (MB)", "{:.0f}"), ("f1_macro", "F1 macro en prueba", "{:.4f}")]
    for ax, (k, t, f) in zip(axes, specs):
        b = ax.barh(names, df[k], color=col)
        ax.invert_yaxis()
        ax.set_title(t, fontsize=10.5)
        ax.grid(axis="y", visible=False)
        ends = df.lat_p95_ms if k == "lat_media_ms" else df[k]
        for rect, v, e in zip(b, df[k], ends):
            ax.text(e, rect.get_y() + rect.get_height() / 2, "  " + f.format(v), va="center", fontsize=8, color=INK2)
        if k == "f1_macro":
            ax.set_xlim(max(0, df[k].min() - 0.02), 1.0)
        if k == "lat_media_ms":
            ax.errorbar(df.lat_media_ms, range(len(df)), xerr=[np.zeros(len(df)), df.lat_p95_ms - df.lat_media_ms],
                        fmt="none", ecolor=INK2, capsize=3, lw=1)
            ax.set_xscale("log")
            ax.set_xlim(0.3, 400)
            ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100], ["0,5", "1", "2", "5", "10", "20", "50", "100"])
            ax.set_title("Latencia media y p95, lote 1 (ms, escala log.)", fontsize=10.5)
        if ax is axes[1] or ax is axes[3]:
            ax.set_yticklabels([])
    fig.suptitle("Comparación de variantes del modelo (CPU, 4 hilos, lote 1)", fontweight="bold")
    fig.tight_layout()
    save(fig, C.FIG_DIR / "12_comparacion_variantes.png")

    fig, ax = plt.subplots(figsize=(9, 3.8))
    data = [lat[lat.id == i].latencia_ms.to_numpy() for i in df.id]
    bp = ax.boxplot(data, orientation="horizontal", tick_labels=names, showfliers=False, patch_artist=True, widths=0.55)
    for patch, c in zip(bp["boxes"], col):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
        patch.set_edgecolor(AXIS)
    for m in bp["medians"]:
        m.set_color("#0b0b0b")
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20, 50, 100], ["0,5", "1", "2", "5", "10", "20", "50", "100"])
    ax.axvline(C.PROD_REQ["latencia_p95_modelo_ms"], color=C_ERR, ls="--", lw=1)
    ax.annotate(f"objetivo p95 = {C.PROD_REQ['latencia_p95_modelo_ms']} ms", (C.PROD_REQ["latencia_p95_modelo_ms"], len(df) + 0.35),
                xytext=(-4, 0), textcoords="offset points", ha="right", va="center", color=C_ERR, fontsize=8)
    ax.set_xlabel(f"Latencia por imagen (ms, escala logarítmica) · {RONDAS * C.BENCH_CFG['repeticiones']} mediciones por variante")
    ax.set_title("Distribución de la latencia del modelo (sin valores atípicos)")
    ax.grid(axis="y", visible=False)
    save(fig, C.FIG_DIR / "13_latencias_variantes.png")


def main():
    start_log("09_comparar_variantes", C.LOGS_DIR)
    set_seed(C.SEED)
    torch.set_num_threads(C.BENCH_CFG["hilos_cpu"])
    model, ckpt = load_source_model("cpu")
    mean, std, size = ckpt["mean"], ckpt["std"], ckpt["img_size"]
    imgs, y, df_test = cached_split("test", size)
    variantes = [v for v in VARIANTES if v["ruta"].exists()]
    for v in VARIANTES:
        if v not in variantes:
            print(f"AVISO: no existe {v['ruta'].name}; se omite {v['nombre']}")

    # Imágenes reales para latencia (las primeras 300 de una permutación fija del conjunto de prueba)
    rng = np.random.default_rng(C.SEED)
    sel = rng.permutation(len(imgs))[:C.BENCH_CFG["repeticiones"]]
    bench_imgs = C.CACHE_DIR / "bench_imgs.npy"
    np.save(bench_imgs, np.asarray(imgs[np.sort(sel)]))

    # --- Calidad (todo el conjunto de prueba) -------------------------------
    rows, ref = [], None
    for v in variantes:
        run = torch_runner(model) if v["tipo"] == "torch" else ort_runner(make_session(v["ruta"], C.BENCH_CFG["hilos_cpu"]))
        logits = predict_logits(run, imgs, mean, std, C.BENCH_CFG["lote_calidad"])
        yp, prob = logits.argmax(1), softmax(logits)
        if ref is None:
            ref = (yp, prob)
        q = quality_metrics(y, yp, ckpt["classes"])
        size_mb = v["ruta"].stat().st_size / 1e6
        rows.append({"id": v["id"], "nombre": v["nombre"], "archivo": v["ruta"].name,
                     "tamano_mb": round(size_mb, 2),
                     "tamano_gzip_mb": round(len(gzip.compress(v["ruta"].read_bytes(), 9)) / 1e6, 2),
                     **q,
                     "coincide_con_original_pct": round(100 * float((yp == ref[0]).mean()), 2),
                     "prob_diferencia_max": round(float(np.abs(prob - ref[1]).max()), 4)})
        print(f"{v['nombre']}: {q}")
    df = pd.DataFrame(rows)

    # --- Latencia y memoria (procesos aislados, rondas alternadas) ----------
    lat_rows, mem = [], {v["id"]: [] for v in variantes}
    runtimes = {}
    for r in range(RONDAS):
        for v in variantes:
            b = bench_subprocess(v, bench_imgs)
            runtimes[v["id"]] = b["runtime"]
            mem[v["id"]].append(b)
            lat_rows += [{"id": v["id"], "ronda": r + 1, "latencia_ms": t} for t in b["latencias_ms"]]
            print(f"ronda {r + 1} · {v['nombre']}: media {np.mean(b['latencias_ms']):.2f} ms · "
                  f"p95 {np.percentile(b['latencias_ms'], 95):.2f} ms · RAM pico {b['ram_pico_mb']} MB")
    lat = pd.DataFrame(lat_rows)
    lat.to_csv(C.OPT_DIR / "latencias_ms.csv", index=False)
    for k, f in {"lat_media_ms": np.mean, "lat_p50_ms": lambda a: np.percentile(a, 50),
                 "lat_p95_ms": lambda a: np.percentile(a, 95), "lat_p99_ms": lambda a: np.percentile(a, 99),
                 "lat_desv_ms": np.std}.items():
        df[k] = [round(float(f(lat[lat.id == i].latencia_ms.to_numpy())), 2) for i in df.id]
    df["imagenes_por_s"] = (1000 / df.lat_media_ms).round(1)
    for k in ("ram_runtime_mb", "ram_tras_carga_mb", "ram_tras_inferencia_mb", "ram_pico_mb"):
        df[k] = [round(float(np.median([m[k] for m in mem[i]])), 1) for i in df.id]
    df["ram_modelo_mb"] = (df.ram_tras_inferencia_mb - df.ram_runtime_mb).round(1)
    df["runtime"] = [runtimes[i] for i in df.id]

    # --- Selección ----------------------------------------------------------
    elegido, checks = select(df)
    df["cumple_requisitos"] = [all(checks[i].values()) for i in df.id]
    df["seleccionado"] = df.id == elegido
    df.to_csv(C.OPT_DIR / "comparacion_variantes.csv", index=False)
    (C.OPT_DIR / "comparacion_variantes.md").write_text(df.set_index("nombre").T.to_markdown(), encoding="utf-8")
    pre = preprocessing_latency(df_test, size, mean, std)
    save_json({"elegido": elegido, "regla": select.__doc__.split("\n", 1)[1].strip(),
               "requisitos": C.PROD_REQ, "verificacion": checks, "preprocesamiento_servicio": pre},
              C.OPT_DIR / "seleccion.json")
    save_json({"entorno": environment_info(), "cpu_nucleos_fisicos": psutil.cpu_count(logical=False),
               "cpu_nucleos_logicos": psutil.cpu_count(), "ram_total_gb": round(psutil.virtual_memory().total / 2**30, 1),
               "procesador": platform.processor(), "onnxruntime": ort.__version__, "condiciones": C.BENCH_CFG,
               "rondas": RONDAS, "imagenes_latencia": "300 imágenes reales del conjunto de prueba (permutación fija, semilla 42)",
               "imagenes_calidad": int(len(y))}, C.OPT_DIR / "entorno_benchmark.json")
    print("\n" + df.set_index("nombre").T.to_string())
    print(f"\nPreprocesamiento del servicio: {pre}")
    print(f"Seleccionado: {elegido}")
    plot(df, lat)


if __name__ == "__main__":
    if "--solo-graficos" in sys.argv:   # regenera las figuras desde los CSV ya medidos
        plot(pd.read_csv(C.OPT_DIR / "comparacion_variantes.csv"), pd.read_csv(C.OPT_DIR / "latencias_ms.csv"))
    else:
        main()
