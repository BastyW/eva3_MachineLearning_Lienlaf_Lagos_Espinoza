"""
Paso 3 · Preparación de datos y partición sin fuga (Etapa B, criterio 3.1.3).

1. Control de duplicados:
   * MD5 del archivo -> copias exactas. Dentro de una clase se conserva una sola;
     si la misma imagen aparece en dos clases distintas (etiqueta contradictoria)
     se eliminan todas sus copias.
   * dHash perceptual de 64 bits -> imágenes casi idénticas (misma hoja
     re-guardada, recortes mínimos). Se agrupan para que el grupo completo caiga
     en una sola partición.
2. Partición estratificada POR GRUPOS 70/15/15 con semilla 42: se mantiene la
   proporción de cada clase y ningún grupo de imágenes casi idénticas se reparte
   entre particiones. PlantVillage no trae conjunto de prueba oficial, así que el
   15 % de prueba se separa aquí y queda aislado hasta 06_evaluar_modelos.py.
3. Media y desviación por canal calculadas SOLO con entrenamiento (para la CNN propia).
4. Figura de aumento de datos (antes/después), solo con imágenes de entrenamiento.

Uso:  python 03_particionar_datos.py
"""
import hashlib
from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms as T

from src import config as C
from src.data import PlantVillageDataset, augmentation_ops, list_class_images, make_loader, pretty_class
from src.plots import save
from src.utils import save_json, set_seed, start_log


# --------------------------------------------------------------------------
# Hashing
# --------------------------------------------------------------------------
def hash_file(rel_path: str):
    p = C.IMAGES_DIR / rel_path
    data = p.read_bytes()
    md5 = hashlib.md5(data).hexdigest()
    with Image.open(p) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()            # dHash: gradiente horizontal
    dhash = int("".join("1" if b else "0" for b in bits), 2)
    return md5, f"{dhash:016x}"


class UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# --------------------------------------------------------------------------
# Partición estratificada por grupos
# --------------------------------------------------------------------------
def group_stratified_split(df: pd.DataFrame, ratios: dict, seed: int) -> pd.Series:
    """Asigna cada grupo a la partición con mayor déficit respecto de su cuota,
    clase por clase. Resultado: proporciones ~70/15/15 por clase y grupos intactos."""
    rng = np.random.default_rng(seed)
    names = list(ratios)
    split = pd.Series(index=df.index, dtype=object)
    for _, dc in df.groupby("label", sort=True):
        groups = dc.groupby("group_id").groups               # group_id -> índices
        gids = list(groups)
        rng.shuffle(gids)
        gids.sort(key=lambda g: -len(groups[g]))             # grupos grandes primero (estable)
        target = {s: ratios[s] * len(dc) for s in names}
        filled = dict.fromkeys(names, 0)
        for g in gids:
            s = max(names, key=lambda k: (target[k] - filled[k]) / target[k])
            split.loc[groups[g]] = s
            filled[s] += len(groups[g])
    return split


def main():
    start_log("03_particionar_datos", C.LOGS_DIR)
    set_seed(C.SEED)
    classes = sorted(p.name for p in C.IMAGES_DIR.iterdir() if p.is_dir())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    save_json(classes, C.SPLITS_DIR / "classes.json")

    files = [(f"{c}/{f.name}", c) for c in classes for f in list_class_images(c)]
    df = pd.DataFrame(files, columns=["path", "label"])
    print(f"Imágenes encontradas: {len(df)}")

    # ---- 1. Hashes ---------------------------------------------------------
    print("Calculando MD5 y dHash (paralelo)...")
    with Pool(C.NUM_WORKERS) as pool:
        hashes = pool.map(hash_file, df["path"], chunksize=256)
    df["md5"], df["dhash"] = zip(*hashes)

    log = []
    # Copias exactas con etiquetas contradictorias -> eliminar todas
    md5_labels = df.groupby("md5")["label"].nunique()
    conflict = set(md5_labels[md5_labels > 1].index)
    for _, r in df[df["md5"].isin(conflict)].iterrows():
        log.append({"path": r["path"], "accion": "eliminada", "motivo": "copia exacta en otra clase (etiqueta contradictoria)"})
    df = df[~df["md5"].isin(conflict)]
    # Copias exactas dentro de la misma clase -> conservar la primera
    dup = df.duplicated(subset=["md5"], keep="first")
    for _, r in df[dup].iterrows():
        log.append({"path": r["path"], "accion": "eliminada", "motivo": "copia exacta (MD5) dentro de la clase"})
    df = df[~dup].reset_index(drop=True)

    # Grupos de casi-duplicados (mismo dHash dentro de la clase)
    uf = UnionFind(len(df))
    for _, idx in df.groupby(["label", "dhash"]).groups.items():
        idx = list(idx)
        for j in idx[1:]:
            uf.union(idx[0], j)
    df["group_id"] = [uf.find(i) for i in range(len(df))]
    gsize = df.groupby("group_id").size()
    cross = df.groupby("dhash")["label"].nunique()
    print(f"Conflictos de etiqueta eliminados: {len(conflict)} hashes | "
          f"copias exactas eliminadas: {int(dup.sum())} | imágenes finales: {len(df)}")
    print(f"Grupos: {len(gsize)} | grupos con >1 imagen: {(gsize > 1).sum()} "
          f"({int(gsize[gsize > 1].sum())} imágenes) | grupo máx: {gsize.max()}")
    print(f"dHash compartido entre clases distintas (solo informativo): {(cross > 1).sum()}")
    pd.DataFrame(log, columns=["path", "accion", "motivo"]).to_csv(C.SPLITS_DIR / "limpieza_log.csv", index=False)

    # ---- 2. Partición ------------------------------------------------------
    df["label_idx"] = df["label"].map(class_to_idx)
    df["split"] = group_stratified_split(df, C.SPLIT_RATIOS, C.SEED)

    # Verificaciones anti-fuga
    for col in ("path", "md5", "group_id"):
        per_split = [set(df.loc[df["split"] == s, col]) for s in C.SPLIT_RATIOS]
        overlap = (per_split[0] & per_split[1]) | (per_split[0] & per_split[2]) | (per_split[1] & per_split[2])
        assert not overlap, f"Fuga detectada en columna {col}: {len(overlap)}"
    dh = [set(df.loc[(df["split"] == s), "label"] + df.loc[(df["split"] == s), "dhash"]) for s in C.SPLIT_RATIOS]
    assert not (dh[0] & dh[1]) and not (dh[0] & dh[2]) and not (dh[1] & dh[2]), "Fuga por casi-duplicados"
    print("Verificación anti-fuga OK: ninguna ruta, MD5, dHash ni grupo se repite entre particiones.")

    cols = ["path", "label", "label_idx", "group_id", "md5", "dhash"]
    for s in C.SPLIT_RATIOS:
        df.loc[df["split"] == s, cols].to_csv(C.SPLITS_DIR / f"{s}.csv", index=False)

    tabla = df.pivot_table(index="label", columns="split", values="path", aggfunc="count", fill_value=0)
    tabla = tabla[list(C.SPLIT_RATIOS)]
    tabla["total"] = tabla.sum(axis=1)
    tabla.to_csv(C.METRICS_DIR / "particion_por_clase.csv")
    resumen = {s: int((df["split"] == s).sum()) for s in C.SPLIT_RATIOS}
    resumen.update({f"pct_{s}": round(100 * v / len(df), 2) for s, v in list(resumen.items())})
    resumen.update({"total": len(df), "semilla": C.SEED, "ratios_objetivo": C.SPLIT_RATIOS,
                    "copias_exactas_eliminadas": int(dup.sum()), "hashes_con_conflicto": len(conflict),
                    "grupos": int(len(gsize)), "grupos_multi_imagen": int((gsize > 1).sum())})
    save_json(resumen, C.SPLITS_DIR / "split_resumen.json")
    print("Partición:", {k: resumen[k] for k in ("train", "val", "test", "pct_train", "pct_val", "pct_test")})

    # ---- 3. Normalización con estadísticas SOLO de entrenamiento -----------
    size = C.CNN_CFG["img_size"]
    tr = df[df["split"] == "train"]
    loader = make_loader(tr, T.Compose([T.Resize((size, size), antialias=True), T.ToTensor()]),
                         batch_size=256, shuffle=False)
    s, s2, n = torch.zeros(3, dtype=torch.float64), torch.zeros(3, dtype=torch.float64), 0
    for x, _ in loader:
        x = x.double()
        s += x.sum(dim=(0, 2, 3))
        s2 += (x ** 2).sum(dim=(0, 2, 3))
        n += x.numel() // 3
    mean = (s / n)
    std = (s2 / n - mean ** 2).sqrt()
    stats = {"mean": [round(v, 4) for v in mean.tolist()], "std": [round(v, 4) for v in std.tolist()],
             "calculado_sobre": f"train ({len(tr)} imágenes) a {size}x{size}"}
    save_json(stats, C.SPLITS_DIR / "norm_stats.json")
    print(f"Normalización (solo train): {stats}")

    # ---- 4. Evidencia de aumento de datos (antes / después) ---------------
    ds = PlantVillageDataset(tr.reset_index(drop=True))
    rng = np.random.default_rng(C.SEED)
    ids = rng.choice(len(ds), 4, replace=False)
    img_size = 224
    base = T.Resize((img_size, img_size), antialias=True)
    ops = augmentation_ops(img_size)
    single = [
        ("Recorte/zoom\naleatorio", ops[0]),
        ("Volteo\nhorizontal", T.RandomHorizontalFlip(p=1.0)),
        ("Volteo\nvertical", T.RandomVerticalFlip(p=1.0)),
        ("Rotación\n90°", T.RandomRotation((90, 90))),
        ("Brillo/contraste\n(ColorJitter)", ops[4]),
        ("Pipeline completo\n(todas al azar)", T.Compose(ops)),
    ]
    torch.manual_seed(C.SEED)
    fig, axes = plt.subplots(len(ids), len(single) + 1, figsize=(2.2 * (len(single) + 1), 2.4 * len(ids)))
    for r, i in enumerate(ids):
        img = ds.load_image(int(i))
        axes[r, 0].imshow(base(img))
        axes[r, 0].set_title("Original" if r == 0 else "", fontsize=9)
        axes[r, 0].set_ylabel(pretty_class(ds.paths[i].split("/")[0]).replace(" · ", "\n"), fontsize=7.5)
        for c, (name, op) in enumerate(single, start=1):
            axes[r, c].imshow(op(base(img)))
            if r == 0:
                axes[r, c].set_title(name, fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
    fig.suptitle("Aumento de datos (aplicado solo al conjunto de entrenamiento)", fontweight="bold")
    fig.tight_layout()
    save(fig, C.FIG_DIR / "04_aumento_datos.png")


if __name__ == "__main__":
    main()
