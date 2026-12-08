"""
Diagrama de arquitectura de la solución (Evaluación 4 · Etapa C).
Uso: python docs/arquitectura.py   ->   outputs/figures/14_arquitectura.png
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INK, INK2, MUTED, LINE = "#1b1b19", "#55544f", "#8a8983", "#c9c8bf"
FILL = {"user": "#eef3fb", "svc": "#f3f8f4", "model": "#fdf1e8", "ops": "#f4f3ef", "data": "#ffffff"}
EDGE = {"user": "#2a78d6", "svc": "#2f7d4f", "model": "#eb6834", "ops": "#8a8983", "data": "#8a8983"}


def box(ax, x, y, w, h, title, lines=(), kind="svc", title_size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                                fc=FILL[kind], ec=EDGE[kind], lw=1.3))
    ax.text(x + w / 2, y + h - 0.028, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=INK)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.068 - i * 0.032, t, ha="center", va="top", fontsize=7.6, color=INK2)


def arrow(ax, p, q, text=None, dy=0.012, color=INK2, style="-|>", ls="-", rad=0.0, ha="center"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, color=color, lw=1.2, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + dy, text, ha=ha, va="bottom", fontsize=7.2, color=INK2)


def main():
    fig, ax = plt.subplots(figsize=(13, 7.4))
    ax.set_xlim(0, 1.3)
    ax.set_ylim(0, 0.76)
    ax.axis("off")

    # Usuario y cliente
    box(ax, 0.01, 0.50, 0.15, 0.16, "Usuario", ["Personal del vivero", "o empresa agrícola"], "user")
    box(ax, 0.01, 0.26, 0.15, 0.17, "Cliente", ["Página web (navegador)", "curl / script Python", "otros sistemas (API)"], "user")
    arrow(ax, (0.085, 0.50), (0.085, 0.43))
    ax.text(0.095, 0.462, "foto de la hoja", fontsize=7.2, color=INK2)

    # Servicio de inferencia
    ax.add_patch(FancyBboxPatch((0.22, 0.17), 0.80, 0.53, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc="#fbfbf9", ec=EDGE["svc"], lw=1.6, ls="--"))
    ax.text(0.235, 0.685, "Servicio de inferencia · FastAPI + uvicorn · PC del vivero (local / edge), CPU",
            fontsize=10, fontweight="bold", color=EDGE["svc"], va="top")
    y, h, w = 0.43, 0.19, 0.136
    xs = [0.235, 0.39, 0.545, 0.70, 0.855]
    box(ax, xs[0], y, w, h, "1. Recepción", ["POST /predict", "multipart, campo", "«imagen»", "X-API-Key opcional"])
    box(ax, xs[1], y, w, h, "2. Validación", ["extensión y tipo", "≤ 5 MB, JPEG/PNG", "real (Pillow)", "32–6000 px por lado"])
    box(ax, xs[2], y, w, h, "3. Preproceso", ["RGB, 224×224", "bilineal", "normalización", "ImageNet (NCHW)"])
    box(ax, xs[3], y, w, h, "4. Modelo", ["MobileNetV2", "ONNX INT8 estática", "ONNX Runtime", "(CPU, 4 hilos)"], "model")
    box(ax, xs[4], y, w, h, "5. Postproceso", ["softmax, top-3", "cultivo y estado", "confianza < 0,90:", "revisión humana"])
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + w, y + h / 2), (b, y + h / 2))
    arrow(ax, (0.16, 0.37), (xs[0], y + 0.06), "HTTP", dy=0.004)

    # Respuesta
    arrow(ax, (xs[4] + w / 2, y), (0.16, 0.29), rad=-0.12, color=EDGE["svc"])
    ax.text(0.58, 0.215, "Respuesta JSON: clase, cultivo, estado (sana/enferma), confianza, top-3, versión del modelo, tiempos, request_id",
            ha="center", fontsize=7.8, color=EDGE["svc"])
    ax.text(0.58, 0.188, "Errores: JSON con código (400 · 401 · 413 · 415 · 422 · 500) y detalle legible",
            ha="center", fontsize=7.6, color=INK2)
    # Rechazo desde validación
    arrow(ax, (xs[1] + w / 2, y), (0.16, 0.31), rad=-0.05, color="#b3261e", ls="--")
    ax.text(0.40, 0.355, "entrada rechazada", fontsize=7.2, color="#b3261e")

    # Registro de modelos y registro de eventos
    box(ax, 1.06, 0.50, 0.23, 0.19, "Registro de modelos", ["modelos/<versión>/", "artefacto .onnx", "model_card.json (SHA-256,", "clases, preproceso, métricas)"], "data")
    box(ax, 1.06, 0.26, 0.23, 0.17, "Registro de eventos", ["logs/servicio.log (JSON)", "inicio, predicción, rechazo", "sin imágenes ni nombres"], "data")
    arrow(ax, (1.06, 0.60), (xs[3] + w / 2, y + h), rad=0.18)
    ax.text(1.175, 0.462, "se carga al arrancar · verifica SHA-256", ha="center", fontsize=7.2, color=INK2)
    arrow(ax, (xs[4] + w, y + 0.03), (1.06, 0.36), rad=-0.1)

    # Operación: repositorio, CI y actualización
    oy, oh = 0.02, 0.12
    box(ax, 0.22, oy, 0.21, oh, "Repositorio GitHub", ["código, pruebas, modelos", "versionados, tags de release"], "ops")
    box(ax, 0.48, oy, 0.21, oh, "GitHub Actions (CI)", ["push / pull request: pytest", "+ prueba de humo HTTP"], "ops")
    box(ax, 0.74, oy, 0.24, oh, "Actualización / reversión", ["git pull del tag aprobado + reinicio", "volver: MODELO_VERSION anterior"], "ops")
    box(ax, 1.06, oy, 0.23, oh, "Optimización (offline)", ["scripts 07–10: ONNX, INT8,", "poda, comparación, publicación"], "ops")
    arrow(ax, (0.43, oy + oh / 2), (0.48, oy + oh / 2))
    arrow(ax, (0.69, oy + oh / 2), (0.74, oy + oh / 2), "si pasa", dy=0.004)
    arrow(ax, (0.86, oy + oh), (0.86, 0.17), ls="--", color=MUTED)
    arrow(ax, (1.175, oy + oh), (1.175, 0.26), ls="--", color=MUTED)
    ax.annotate("publica nueva versión", (1.18, 0.20), fontsize=7, color=MUTED)

    out = ROOT / "outputs" / "figures" / "14_arquitectura.png"
    fig.savefig(out, dpi=170, bbox_inches="tight", facecolor="white")
    print(out)


if __name__ == "__main__":
    main()
