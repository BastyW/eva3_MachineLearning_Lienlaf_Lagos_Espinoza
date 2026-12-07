"""
Paso 11 · Prueba del servicio desplegado (Etapa E).

Se ejecuta contra el servicio YA LEVANTADO (local o cloud) por HTTP, como lo haría
un cliente real:
  1. Disponibilidad: GET /health y GET /version.
  2. 8 solicitudes válidas: una imagen de cada cultivo de ejemplos/validas/.
  3. 4 solicitudes inválidas: texto con extensión .jpg, JPEG truncado, imagen de
     16x16 px y un PNG de más de 5 MB (generado en memoria).
  4. Latencia de la API: 50 solicitudes válidas tras 5 de calentamiento.
Registra salida, código HTTP, tiempo de respuesta y comportamiento ante errores.

Salidas: outputs/servicio/pruebas_servicio.csv / .md / .json, latencia_api.json
         outputs/servicio/registro_servicio.log (copia de logs/servicio.log, si es local)
Uso:     python 11_probar_servicio.py [URL]        (por defecto http://127.0.0.1:8000)
"""
import io
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
EJ = ROOT / "ejemplos"
OUT = ROOT / "outputs" / "servicio"


def png_grande():
    arr = np.random.default_rng(42).integers(0, 255, (1400, 1400, 3), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG", compress_level=0)
    return buf.getvalue()


def main(url="http://127.0.0.1:8000"):
    OUT.mkdir(parents=True, exist_ok=True)
    esperado = {e["archivo"]: e for e in json.loads((EJ / "esperado.json").read_text(encoding="utf-8"))["imagenes"]}
    c = httpx.Client(base_url=url, timeout=30)

    t0 = time.perf_counter()
    h = c.get("/health")
    health = {"status": h.status_code, "ms": round(1000 * (time.perf_counter() - t0), 1), **h.json()}
    version = c.get("/version").json()
    print(f"GET /health -> {h.status_code} en {health['ms']} ms: {h.json()}")

    casos = [("válida", p.name, p.read_bytes(), "image/jpeg", esperado[p.name]["clase_real"])
             for p in sorted((EJ / "validas").glob("*.jpg"))]
    casos += [
        ("inválida", "documento_no_imagen.jpg", (EJ / "invalidas" / "documento_no_imagen.jpg").read_bytes(), "image/jpeg",
         "texto con extensión .jpg"),
        ("inválida", "jpeg_truncado.jpg", (EJ / "invalidas" / "jpeg_truncado.jpg").read_bytes(), "image/jpeg",
         "JPEG cortado al 20 %"),
        ("inválida", "imagen_16x16.png", (EJ / "invalidas" / "imagen_16x16.png").read_bytes(), "image/png",
         "imagen de 16x16 px"),
        ("inválida", "png_mayor_5mb.png", png_grande(), "image/png", "PNG de más de 5 MB"),
    ]

    filas = []
    for n, (tipo, nombre, datos, ctype, real) in enumerate(casos, 1):
        t0 = time.perf_counter()
        r = c.post("/predict", files={"imagen": (nombre, datos, ctype)})
        ms = round(1000 * (time.perf_counter() - t0), 1)
        d = r.json()
        fila = {"n": n, "tipo": tipo, "archivo": nombre, "kb": round(len(datos) / 1024, 1), "esperado": real,
                "http": r.status_code, "tiempo_cliente_ms": ms, "request_id": d.get("request_id")}
        if r.status_code == 200:
            fila.update({"clase_predicha": d["clase"], "cultivo": d["cultivo"], "estado": d["estado"],
                         "confianza": d["confianza"], "correcta": d["clase"] == real,
                         "revision_humana": d["revision_humana"], "modelo_ms": d["tiempos_ms"]["modelo"],
                         "servidor_ms": d["tiempos_ms"]["total_servidor"]})
        else:
            fila.update({"error": d.get("error"), "detalle": d.get("detalle")})
        filas.append(fila)
        print(f"{n:>2}. {tipo:<8} {nombre:<55} HTTP {r.status_code} · {ms:>6} ms · "
              + (f"{d['clase']} ({d['confianza']:.1%})" if r.status_code == 200 else f"{d['error']}: {d['detalle']}"))

    # Latencia de la API (solicitud completa: subida + validación + inferencia + respuesta)
    validas = [x for x in casos if x[0] == "válida"]
    tiempos = []
    for i in range(55):
        _, nombre, datos, ctype, _ = validas[i % len(validas)]
        t0 = time.perf_counter()
        r = c.post("/predict", files={"imagen": (nombre, datos, ctype)})
        if i >= 5:
            assert r.status_code == 200
            tiempos.append(1000 * (time.perf_counter() - t0))
    t = np.array(tiempos)
    lat = {"solicitudes": len(t), "calentamiento": 5, "media_ms": round(float(t.mean()), 1),
           "p50_ms": round(float(np.percentile(t, 50)), 1), "p95_ms": round(float(np.percentile(t, 95)), 1),
           "max_ms": round(float(t.max()), 1)}
    print(f"Latencia API ({lat['solicitudes']} solicitudes): media {lat['media_ms']} ms · p95 {lat['p95_ms']} ms")

    df = pd.DataFrame(filas)
    df.to_csv(OUT / "pruebas_servicio.csv", index=False)
    (OUT / "pruebas_servicio.md").write_text(df.astype(object).fillna("").to_markdown(index=False), encoding="utf-8")
    resumen = {"fecha": datetime.now().isoformat(timespec="seconds"), "url": url, "health": health,
               "modelo": {k: version[k] for k in ("version", "variante", "sha256", "archivo")},
               "validas": int((df.tipo == "válida").sum()),
               "validas_http_200": int(((df.tipo == "válida") & (df.http == 200)).sum()),
               "validas_correctas": int(df.get("correcta", pd.Series(dtype=bool)).fillna(False).sum()),
               "clases_distintas": int(df[df.tipo == "válida"].esperado.nunique()),
               "invalidas": int((df.tipo == "inválida").sum()),
               "invalidas_rechazadas": int(((df.tipo == "inválida") & (df.http >= 400)).sum()),
               "latencia_api": lat}
    (OUT / "pruebas_servicio.json").write_text(json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    log = ROOT / "logs" / "servicio.log"
    if log.exists() and url.startswith(("http://127.0.0.1", "http://localhost")):
        shutil.copy(log, OUT / "registro_servicio.log")
    print(json.dumps({k: v for k, v in resumen.items() if k != "latencia_api"}, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:2])
