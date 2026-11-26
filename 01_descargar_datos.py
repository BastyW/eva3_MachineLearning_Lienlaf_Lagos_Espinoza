"""
Paso 1 · Descarga y extracción del dataset PlantVillage.

Fuente: misma URL que usa TensorFlow Datasets ('plant_village', v1.0.2), que
apunta a la versión sin aumento publicada en Mendeley Data
(https://data.mendeley.com/datasets/tywbtsjrjv/1). Igual que TFDS, se descarta
la carpeta 'Background_without_leaves' (no pertenece al PlantVillage original),
quedando 54.303 imágenes en 38 clases.

Uso:  python 01_descargar_datos.py
"""
import hashlib
import shutil
import urllib.request
import zipfile

from src import config as C
from src.utils import start_log


def download(url, dest):
    if dest.exists() and dest.stat().st_size > 100_000_000:
        print(f"ZIP ya descargado: {dest} ({dest.stat().st_size / 1e6:.0f} MB)")
        return
    print(f"Descargando {url}\n  -> {dest}")
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        done = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.0f} / {total / 1e6:.0f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main():
    start_log("01_descargar_datos", C.LOGS_DIR)
    download(C.DATA_URL, C.RAW_ZIP)
    print(f"SHA-256 del ZIP: {sha256(C.RAW_ZIP)}")

    if not C.IMAGES_DIR.exists():
        print(f"Extrayendo en {C.RAW_DIR} ...")
        with zipfile.ZipFile(C.RAW_ZIP) as z:
            z.extractall(C.RAW_DIR)

    for name in C.EXCLUDED_FOLDERS:
        d = C.IMAGES_DIR / name
        if d.exists():
            n = sum(1 for _ in d.iterdir())
            shutil.rmtree(d)
            print(f"Excluida carpeta '{name}' ({n} imágenes), igual que TFDS.")

    classes = sorted(p.name for p in C.IMAGES_DIR.iterdir() if p.is_dir())
    n_imgs = sum(1 for c in classes for f in (C.IMAGES_DIR / c).iterdir() if f.suffix.lower() == ".jpg")
    print(f"Clases: {len(classes)} | Imágenes .jpg: {n_imgs} (se ignoran 1 .png y 1 .jpeg, igual que TFDS)")
    assert len(classes) == 38, "Se esperaban 38 clases"


if __name__ == "__main__":
    main()
