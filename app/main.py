"""
API de inferencia (FastAPI) del clasificador de hojas · Evaluación 4.

Endpoints
  GET  /          página web para subir una foto y ver el resultado
  GET  /health    disponibilidad del servicio y versión del modelo cargado
  GET  /version   ficha del modelo (versión, SHA-256, variante, métricas, preprocesamiento)
  POST /predict   multipart/form-data, campo "imagen" (JPEG o PNG) -> clase, confianza y top 3

El modelo se carga una sola vez al arrancar, desde modelos/<MODELO_VERSION>/,
y se verifica su SHA-256: si no coincide, el servicio no arranca. No se reentrena.

Registro (logs/servicio.log, JSON por línea): eventos de arranque, predicción y
error con id de solicitud, tamaño y dimensiones de la imagen, resultado y tiempo.
No se guardan las imágenes ni los nombres de archivo.

Arranque:  uvicorn app.main:app --host 127.0.0.1 --port 8000
"""
from __future__ import annotations

import hmac
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from logging.handlers import RotatingFileHandler
from pathlib import Path

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse

from .config import Settings, get_settings
from .inference import Clasificador
from .validation import ErrorEntrada, validar_imagen

API_VERSION = "1.0.0"
STATIC = Path(__file__).parent / "static"


def setup_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("servicio")
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):
        log.removeHandler(h)
        h.close()
    fh = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(message)s"))
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    log.addHandler(sh)
    return log


def evento(log: logging.Logger, tipo: str, **datos) -> None:
    log.info(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "evento": tipo, **datos}, ensure_ascii=False))


def create_app(settings: Settings | None = None) -> FastAPI:
    s = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.log = setup_logger(s.log_path)
        t0 = time.perf_counter()
        app.state.modelo = Clasificador(s.modelo_dir, threads=s.hilos)
        m = app.state.modelo
        evento(app.state.log, "inicio", api_version=API_VERSION, modelo_version=m.version,
               variante=m.card["variante"], sha256=m.card["sha256"][:16],
               carga_ms=round(1000 * (time.perf_counter() - t0), 1), autenticacion=bool(s.api_key))
        yield
        evento(app.state.log, "detencion", modelo_version=m.version)

    app = FastAPI(title="Clasificador de enfermedades en hojas · PlantVillage", version=API_VERSION,
                  description="Evaluación 4 · Machine Learning (INACAP). Modelo MobileNetV2 exportado a ONNX.",
                  lifespan=lifespan)
    app.state.settings = s

    @app.middleware("http")
    async def request_id(request: Request, call_next):
        request.state.rid = uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.rid
        response.headers["X-Tiempo-ms"] = f"{1000 * (time.perf_counter() - t0):.1f}"
        return response

    def error(request: Request, status: int, codigo: str, detalle: str) -> JSONResponse:
        return JSONResponse(status_code=status, content={"error": codigo, "detalle": detalle,
                                                          "request_id": getattr(request.state, "rid", None)})

    @app.exception_handler(ErrorEntrada)
    async def on_error_entrada(request: Request, exc: ErrorEntrada):
        evento(app.state.log, "entrada_rechazada", request_id=request.state.rid, status=exc.status,
               codigo=exc.codigo, ruta=request.url.path)
        return error(request, exc.status, exc.codigo, exc.detalle)

    @app.exception_handler(RequestValidationError)
    async def on_validation(request: Request, exc: RequestValidationError):
        evento(app.state.log, "entrada_rechazada", request_id=request.state.rid, status=422,
               codigo="solicitud_invalida", ruta=request.url.path)
        return error(request, 422, "solicitud_invalida",
                     "Envíe la imagen como multipart/form-data en el campo 'imagen'.")

    @app.exception_handler(Exception)
    async def on_unexpected(request: Request, exc: Exception):
        evento(app.state.log, "error_interno", request_id=getattr(request.state, "rid", None),
               tipo=type(exc).__name__, ruta=request.url.path)
        return error(request, 500, "error_interno", "Error interno del servicio.")

    def autorizar(request: Request):
        if s.api_key:
            recibida = request.headers.get("X-API-Key", "")
            if not hmac.compare_digest(recibida.encode(), s.api_key.encode()):
                raise ErrorEntrada(401, "no_autorizado", "Falta la cabecera X-API-Key o no es válida.")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/health")
    def health(request: Request):
        m = request.app.state.modelo
        return {"estado": "ok", "api_version": API_VERSION, "modelo_version": m.version,
                "variante": m.card["variante"], "autenticacion": bool(s.api_key)}

    @app.get("/version")
    def version(request: Request):
        c = request.app.state.modelo.card
        return {"api_version": API_VERSION,
                **{k: c[k] for k in ("nombre", "version", "fecha_publicacion", "archivo", "sha256", "variante",
                                     "formato", "opset", "runtime_probado", "preprocesamiento", "entrada", "salida",
                                     "metricas_prueba", "latencia_cpu_lote1_ms", "limitaciones")},
                "clases": len(c["clases"]), "umbral_revision_humana": s.umbral_revision,
                "limites_entrada": {"formatos": ["JPEG", "PNG"], "max_mb": s.max_mb,
                                    "lado_min_px": s.lado_min_px, "lado_max_px": s.lado_max_px}}

    @app.post("/predict", dependencies=[Depends(autorizar)])
    def predict(request: Request, imagen: UploadFile = File(...)):
        t0 = time.perf_counter()
        datos = imagen.file.read(s.max_bytes + 1)
        img = validar_imagen(datos, imagen.filename, imagen.content_type, s)
        m = request.app.state.modelo
        r = m.predict(img)
        revision = r["confianza"] < s.umbral_revision
        total = round(1000 * (time.perf_counter() - t0), 2)
        evento(request.app.state.log, "prediccion", request_id=request.state.rid, bytes=len(datos),
               ancho=img.width, alto=img.height, clase=r["clase"], confianza=r["confianza"],
               revision_humana=revision, modelo_ms=r["tiempos_ms"]["modelo"], total_ms=total,
               modelo_version=m.version)
        return {
            "request_id": request.state.rid,
            "modelo": {"version": m.version, "variante": m.card["variante"]},
            **{k: r[k] for k in ("clase", "clase_legible", "cultivo", "estado", "confianza", "top")},
            "revision_humana": revision,
            "mensaje": ("Confianza baja: se recomienda que una persona revise la hoja." if revision
                        else "Predicción con confianza alta."),
            "tiempos_ms": {**r["tiempos_ms"], "total_servidor": total},
        }

    return app


app = create_app()
