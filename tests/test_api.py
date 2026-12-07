"""Pruebas de la API: disponibilidad, inferencia y validación de entradas inválidas."""
import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import create_app
from conftest import EJEMPLOS, make_settings

VALIDAS = EJEMPLOS / "validas"
INVALIDAS = EJEMPLOS / "invalidas"


def png_bytes(w, h, ruido=False):
    arr = np.random.default_rng(0).integers(0, 255, (h, w, 3), np.uint8) if ruido else np.zeros((h, w, 3), np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


def post(client, nombre, datos, tipo="image/jpeg", **kw):
    return client.post("/predict", files={"imagen": (nombre, datos, tipo)}, **kw)


# --- Disponibilidad ----------------------------------------------------------
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok" and r.json()["modelo_version"] == "1.0.0"
    assert "X-Request-ID" in r.headers


def test_version_expone_ficha(client):
    v = client.get("/version").json()
    assert len(v["sha256"]) == 64 and v["clases"] == 38
    assert v["limites_entrada"]["formatos"] == ["JPEG", "PNG"]


def test_pagina_web(client):
    r = client.get("/")
    assert r.status_code == 200 and "Diagnóstico de hojas" in r.text


# --- Inferencia válida -------------------------------------------------------
def test_predicciones_validas(client, esperado):
    for e in esperado["imagenes"]:
        r = post(client, e["archivo"], (VALIDAS / e["archivo"]).read_bytes())
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["clase"] == e["clase_predicha"]
        assert d["estado"] in {"sana", "enferma"} and len(d["top"]) == 3
        assert d["revision_humana"] == (d["confianza"] < 0.90)
        assert d["modelo"]["version"] == "1.0.0"


def test_png_valido(client):
    jpg = next(VALIDAS.glob("*.jpg"))
    buf = io.BytesIO()
    Image.open(jpg).save(buf, "PNG")
    r = post(client, "hoja.png", buf.getvalue(), "image/png")
    assert r.status_code == 200


# --- Entradas inválidas ------------------------------------------------------
@pytest.mark.parametrize("archivo,status,codigo", [
    ("documento_no_imagen.jpg", 422, "imagen_invalida"),
    ("jpeg_truncado.jpg", 422, "imagen_invalida"),
    ("imagen_16x16.png", 422, "imagen_muy_pequena"),
])
def test_ejemplos_invalidos(client, archivo, status, codigo):
    tipo = "image/png" if archivo.endswith(".png") else "image/jpeg"
    r = post(client, archivo, (INVALIDAS / archivo).read_bytes(), tipo)
    assert r.status_code == status and r.json()["error"] == codigo
    assert r.json()["request_id"]


def test_archivo_vacio(client):
    r = post(client, "vacio.jpg", b"")
    assert r.status_code == 400 and r.json()["error"] == "archivo_vacio"


def test_extension_no_permitida(client):
    r = post(client, "hoja.gif", png_bytes(64, 64), "image/gif")
    assert r.status_code == 415 and r.json()["error"] == "extension_no_permitida"


def test_tipo_de_contenido_no_permitido(client):
    r = post(client, "hoja.png", png_bytes(64, 64), "text/plain")
    assert r.status_code == 415 and r.json()["error"] == "tipo_no_permitido"


def test_formato_real_distinto_al_declarado(client):
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "GIF")
    r = post(client, "hoja.png", buf.getvalue(), "image/png")
    assert r.status_code == 415 and r.json()["error"] == "formato_no_permitido"


def test_archivo_demasiado_grande(tmp_path):
    s = make_settings(tmp_path, max_mb=0.1)
    with TestClient(create_app(s)) as c:
        r = post(c, "grande.png", png_bytes(400, 400, ruido=True), "image/png")
    assert r.status_code == 413 and r.json()["error"] == "archivo_demasiado_grande"


def test_dimensiones_excesivas(tmp_path):
    s = make_settings(tmp_path, lado_max_px=500)
    with TestClient(create_app(s)) as c:
        r = post(c, "ancha.png", png_bytes(800, 100), "image/png")
    assert r.status_code == 413 and r.json()["error"] == "dimensiones_excesivas"


def test_sin_campo_imagen(client):
    r = client.post("/predict", files={"foto": ("x.jpg", b"123", "image/jpeg")})
    assert r.status_code == 422 and r.json()["error"] == "solicitud_invalida"


# --- Seguridad y registro ----------------------------------------------------
def test_clave_api_opcional(tmp_path, esperado):
    s = make_settings(tmp_path, api_key="clave-de-prueba")
    datos = (VALIDAS / esperado["imagenes"][0]["archivo"]).read_bytes()
    with TestClient(create_app(s)) as c:
        assert post(c, "a.jpg", datos).status_code == 401
        assert post(c, "a.jpg", datos, headers={"X-API-Key": "otra"}).status_code == 401
        assert post(c, "a.jpg", datos, headers={"X-API-Key": "clave-de-prueba"}).status_code == 200


def test_registro_sin_imagenes_ni_nombres(client, settings, esperado):
    nombre = esperado["imagenes"][0]["archivo"]
    post(client, nombre, (VALIDAS / nombre).read_bytes())
    post(client, "vacio.jpg", b"")
    lineas = [json.loads(l) for l in settings.log_path.read_text(encoding="utf-8").splitlines()]
    eventos = [l["evento"] for l in lineas]
    assert "inicio" in eventos and "prediccion" in eventos and "entrada_rechazada" in eventos
    texto = settings.log_path.read_text(encoding="utf-8")
    assert nombre not in texto and "vacio.jpg" not in texto
    assert not list(settings.log_path.parent.glob("*.jpg"))
