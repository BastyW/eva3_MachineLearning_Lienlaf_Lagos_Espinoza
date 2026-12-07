"""
Paso 10 · Publicación del artefacto de producción (versionado del modelo).

1. Lee la variante elegida por 09_comparar_variantes.py (outputs/optimizacion/seleccion.json).
2. La copia a modelos/<versión>/ con su ficha model_card.json: SHA-256, clases,
   preprocesamiento, entrada/salida, métricas de prueba, latencia y origen.
   El servicio se niega a arrancar si el SHA-256 no coincide.
3. Prepara ejemplos/ para las pruebas automáticas y la demostración:
   * validas/: 8 imágenes del conjunto de PRUEBA, una por cultivo distinto (semilla 42),
     más un caso difícil ya documentado en la Evaluación 3 (sección 6.3);
   * invalidas/: archivo de texto con extensión .jpg, JPEG truncado e imagen de 16x16;
   * esperado.json: predicción del artefacto publicado para cada imagen válida
     (prueba de regresión: si el modelo o el runtime cambian, la CI lo detecta).

Uso: python 10_publicar_modelo.py
"""
import io
import json
import shutil
from datetime import date

import onnxruntime as ort
import pandas as pd
import torch
from PIL import Image

from app.inference import Clasificador, sha256_file
from src import config as C
from src.data import load_split
from src.utils import load_json, save_json, start_log


def write_examples(model_dir):
    val_dir, inv_dir = C.EXAMPLES_DIR / "validas", C.EXAMPLES_DIR / "invalidas"
    for d in (val_dir, inv_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True)
    test = load_split("test")
    test["cultivo"] = test.label.str.split("___").str[0]
    crops = sorted(test.cultivo.unique())
    picked = pd.Series(crops).sample(n=8, random_state=C.SEED).sort_values()
    rows = []
    for k, crop in enumerate(picked, 1):
        r = test[test.cultivo == crop].sample(n=1, random_state=C.SEED).iloc[0]
        dst = val_dir / f"{k:02d}_{r.label.replace(',', '').replace(' ', '_')}.jpg"
        shutil.copy(C.IMAGES_DIR / r.path, dst)
        rows.append({"archivo": dst.name, "clase_real": r.label, "origen": r.path})
    # Caso difícil documentado en la Evaluación 3 (sección 6.3): tizón tardío con síntomas
    # iniciales que el modelo confundió con hoja sana. Sirve para mostrar la revisión humana.
    hard = "Tomato___Late_blight/image (1625).JPG"
    dst = val_dir / "09_Tomato___Late_blight_caso_dificil.jpg"
    shutil.copy(C.IMAGES_DIR / hard, dst)
    rows.append({"archivo": dst.name, "clase_real": "Tomato___Late_blight", "origen": hard})

    # Entradas inválidas
    (inv_dir / "documento_no_imagen.jpg").write_text("Esto es texto, no una imagen.\n", encoding="utf-8")
    raw = (val_dir / rows[0]["archivo"]).read_bytes()
    (inv_dir / "jpeg_truncado.jpg").write_bytes(raw[: len(raw) // 5])
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (40, 120, 40)).save(buf, "PNG")
    (inv_dir / "imagen_16x16.png").write_bytes(buf.getvalue())

    clf = Clasificador(model_dir, threads=C.BENCH_CFG["hilos_cpu"])
    for row in rows:
        with Image.open(val_dir / row["archivo"]) as im:
            p = clf.predict(im)
        row.update({"clase_predicha": p["clase"], "confianza": p["confianza"], "correcta": p["clase"] == row["clase_real"]})
    save_json({"modelo_version": clf.version, "imagenes": rows}, C.EXAMPLES_DIR / "esperado.json")
    print(pd.DataFrame(rows)[["archivo", "clase_predicha", "confianza", "correcta"]].to_string(index=False))


def main():
    start_log("10_publicar_modelo", C.LOGS_DIR)
    sel = load_json(C.OPT_DIR / "seleccion.json")
    comp = pd.read_csv(C.OPT_DIR / "comparacion_variantes.csv").set_index("id")
    vid = sel["elegido"]
    if vid is None:
        raise SystemExit("Ninguna variante cumple los requisitos: no se publica nada.")
    row = comp.loc[vid]
    src = C.OPT_DIR / row.archivo
    if src.suffix != ".onnx":
        raise SystemExit("El servicio usa ONNX Runtime: la variante elegida debe ser un archivo .onnx")
    ckpt_meta = {k: v for k, v in torch.load(C.PROD_SOURCE_CKPT, map_location="cpu",
                                             weights_only=False).items() if k != "state_dict"}
    version = C.PROD_VERSION
    model_dir = C.MODEL_REGISTRY / version
    model_dir.mkdir(parents=True, exist_ok=True)
    dst = model_dir / f"plantvillage_mobilenetv2_{vid.removeprefix('onnx_')}_v{version}.onnx"
    shutil.copy(src, dst)
    cons = load_json(C.OPT_DIR / "consistencia_onnx.json")
    card = {
        "nombre": "Clasificador de enfermedades en hojas (PlantVillage, 38 clases)",
        "version": version,
        "fecha_publicacion": date.today().isoformat(),
        "archivo": dst.name,
        "sha256": sha256_file(dst),
        "tamano_mb": round(dst.stat().st_size / 1e6, 2),
        "variante": row.nombre,
        "formato": "ONNX",
        "opset": C.OPT_CFG["opset"],
        "runtime_probado": f"onnxruntime {ort.__version__} (CPUExecutionProvider)",
        "origen": {
            "evaluacion": "Evaluación 3 · MobileNetV2 + fine-tuning",
            "checkpoint": str(C.PROD_SOURCE_CKPT.relative_to(C.ROOT)).replace("\\", "/"),
            "epoca": ckpt_meta["epoch"], "val_f1_macro": round(ckpt_meta["val"]["f1_macro"], 4),
            "arquitectura": "MobileNetV2 (Sandler et al., 2018), pesos ImageNet IMAGENET1K_V2, cabeza Dropout 0,3 + Linear 1280->38",
        },
        "preprocesamiento": {"tamano": ckpt_meta["img_size"], "interpolacion": "bilineal (PIL)",
                             "color": "RGB", "escala": "x / 255",
                             "media": list(ckpt_meta["mean"]), "desviacion": list(ckpt_meta["std"]),
                             "disposicion": "NCHW float32"},
        "entrada": cons["io"]["entrada"],
        "salida": {**cons["io"]["salida"], "postproceso": "softmax -> clase de mayor probabilidad"},
        "clases": ckpt_meta["classes"],
        "metricas_prueba": {k: (float(row[k]) if not isinstance(row[k], str) else row[k]) for k in
                            ("accuracy", "f1_macro", "recall_min_clase", "clase_recall_min", "recall_sana_enferma",
                             "errores", "coincide_con_original_pct")},
        "latencia_cpu_lote1_ms": {"media": float(row.lat_media_ms), "p95": float(row.lat_p95_ms)},
        "ram_pico_mb": float(row.ram_pico_mb),
        "umbral_revision_humana": C.PROD_REQ["umbral_revision_humana"],
        "limitaciones": [
            "Entrenado con fotos de laboratorio (una hoja sobre fondo uniforme); en fotos de campo la precisión puede caer.",
            "Solo reconoce las 38 clases de PlantVillage: una hoja de otro cultivo recibirá igualmente una de esas clases.",
            "Con confianza menor al umbral se recomienda revisión humana.",
        ],
    }
    save_json(card, model_dir / "model_card.json")
    print(json.dumps({k: card[k] for k in ("version", "archivo", "sha256", "tamano_mb", "variante")},
                     indent=2, ensure_ascii=False))
    write_examples(model_dir)


if __name__ == "__main__":
    main()
