"""
Paso 2 · Caracterización del dataset (Etapa A, criterio 3.1.1).

Genera:
  outputs/metrics/dataset_por_clase.csv     conteo por clase, cultivo y estado
  outputs/metrics/dataset_resumen.json      volumen, dimensiones, formatos, desbalance
  outputs/figures/01_distribucion_clases.png
  outputs/figures/02_distribucion_cultivos.png
  outputs/figures/03_ejemplos_por_clase.png

Uso:  python 02_analisis_dataset.py
"""
import random
from collections import Counter

import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from src import config as C
from src.data import is_healthy, list_class_images, pretty_class
from src.plots import C_DISEASE, C_HEALTHY, INK2, save
from src.utils import save_json, start_log


def main():
    start_log("02_analisis_dataset", C.LOGS_DIR)
    classes = sorted(p.name for p in C.IMAGES_DIR.iterdir() if p.is_dir())

    rows, sizes, modes, formats = [], Counter(), Counter(), Counter()
    for c in classes:
        files = list_class_images(c)
        for f in files:
            with Image.open(f) as im:  # solo lee la cabecera, no decodifica
                sizes[im.size] += 1
                modes[im.mode] += 1
                formats[im.format] += 1
        crop, _, disease = c.partition("___")
        rows.append({"clase": c, "cultivo": crop, "condicion": disease,
                     "estado": "sana" if is_healthy(c) else "enferma", "imagenes": len(files)})

    df = pd.DataFrame(rows)
    df["porcentaje"] = (100 * df["imagenes"] / df["imagenes"].sum()).round(2)
    df.to_csv(C.METRICS_DIR / "dataset_por_clase.csv", index=False)

    total = int(df["imagenes"].sum())
    resumen = {
        "fuente": C.DATA_URL,
        "imagenes": total,
        "clases": len(classes),
        "cultivos": int(df["cultivo"].nunique()),
        "clases_sanas": int((df["estado"] == "sana").sum()),
        "clases_enfermas": int((df["estado"] == "enferma").sum()),
        "imagenes_sanas": int(df.loc[df["estado"] == "sana", "imagenes"].sum()),
        "imagenes_enfermas": int(df.loc[df["estado"] == "enferma", "imagenes"].sum()),
        "dimensiones": {f"{w}x{h}": n for (w, h), n in sizes.most_common()},
        "modos_color": dict(modes),
        "formatos": dict(formats),
        "clase_mayor": df.loc[df["imagenes"].idxmax(), ["clase", "imagenes"]].to_dict(),
        "clase_menor": df.loc[df["imagenes"].idxmin(), ["clase", "imagenes"]].to_dict(),
        "ratio_desbalance": round(df["imagenes"].max() / df["imagenes"].min(), 1),
    }
    save_json(resumen, C.METRICS_DIR / "dataset_resumen.json")
    for k, v in resumen.items():
        print(f"{k}: {v}")

    # ---- Figura 1: distribución por clase -------------------------------
    d = df.sort_values("imagenes")
    fig, ax = plt.subplots(figsize=(9, 11))
    colors = [C_HEALTHY if s == "sana" else C_DISEASE for s in d["estado"]]
    ax.barh([pretty_class(c) for c in d["clase"]], d["imagenes"], color=colors, height=0.75)
    for y, v in enumerate(d["imagenes"]):
        ax.text(v + 40, y, f"{v:,}".replace(",", "."), va="center", fontsize=7.5, color=INK2)
    ax.set_xlabel("Número de imágenes")
    ax.set_title(f"PlantVillage: {total:,} imágenes en 38 clases".replace(",", "."))
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_HEALTHY), plt.Rectangle((0, 0), 1, 1, color=C_DISEASE)],
              labels=["Hoja sana", "Hoja enferma"], loc="lower right")
    ax.tick_params(axis="y", labelsize=8)
    save(fig, C.FIG_DIR / "01_distribucion_clases.png")

    # ---- Figura 2: por cultivo (sanas vs enfermas) -----------------------
    p = df.pivot_table(index="cultivo", columns="estado", values="imagenes", aggfunc="sum", fill_value=0)
    p = p.loc[p.sum(axis=1).sort_values().index]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(p.index, p["sana"], color=C_HEALTHY, label="Sana", height=0.7)
    ax.barh(p.index, p["enferma"], left=p["sana"], color=C_DISEASE, label="Enferma", height=0.7,
            edgecolor="#fcfcfb", linewidth=1.5)
    ax.set_xlabel("Número de imágenes")
    ax.set_title("Imágenes por cultivo y estado de la hoja")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    save(fig, C.FIG_DIR / "02_distribucion_cultivos.png")

    # ---- Figura 3: un ejemplo por clase -----------------------------------
    rng = random.Random(C.SEED)
    fig, axes = plt.subplots(5, 8, figsize=(16, 11))
    for ax in axes.flat:
        ax.axis("off")
    for ax, c in zip(axes.flat, classes):
        f = rng.choice(list_class_images(c))
        ax.imshow(Image.open(f).convert("RGB"))
        ax.set_title(pretty_class(c).replace(" · ", "\n"), fontsize=7.5, fontweight="normal",
                     color=C_HEALTHY if is_healthy(c) else INK2)
    fig.suptitle("Un ejemplo aleatorio por clase (semilla 42)", fontweight="bold")
    fig.tight_layout()
    save(fig, C.FIG_DIR / "03_ejemplos_por_clase.png")


if __name__ == "__main__":
    main()
