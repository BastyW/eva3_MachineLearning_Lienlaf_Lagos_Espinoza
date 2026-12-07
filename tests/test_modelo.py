"""Pruebas de carga e inferencia del artefacto publicado (sin levantar la API)."""
import json
import shutil

import numpy as np
import pytest
from PIL import Image

from app.inference import Clasificador, ModeloInvalido, normalize, sha256_file, softmax
from conftest import EJEMPLOS, MODEL_DIR


@pytest.fixture(scope="module")
def clf():
    return Clasificador(MODEL_DIR, threads=2)


def test_ficha_del_modelo_es_consistente():
    card = json.loads((MODEL_DIR / "model_card.json").read_text(encoding="utf-8"))
    assert card["version"] == MODEL_DIR.name
    assert sha256_file(MODEL_DIR / card["archivo"]) == card["sha256"]
    assert len(card["clases"]) == 38 and len(set(card["clases"])) == 38
    assert card["preprocesamiento"]["tamano"] == 224


def test_carga_del_modelo(clf):
    assert clf.version == MODEL_DIR.name
    inp = clf.session.get_inputs()[0]
    assert list(inp.shape[1:]) == [3, 224, 224]
    assert clf.session.get_outputs()[0].shape[-1] == 38


def test_rechaza_artefacto_alterado(tmp_path):
    dst = tmp_path / MODEL_DIR.name
    shutil.copytree(MODEL_DIR, dst)
    card = json.loads((dst / "model_card.json").read_text(encoding="utf-8"))
    card["sha256"] = "0" * 64
    (dst / "model_card.json").write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ModeloInvalido):
        Clasificador(dst)


def test_rechaza_directorio_sin_ficha(tmp_path):
    with pytest.raises(ModeloInvalido):
        Clasificador(tmp_path)


def test_preprocesamiento_imagenet():
    blanco = np.full((1, 224, 224, 3), 255, np.uint8)
    x = normalize(blanco, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    np.testing.assert_allclose(x[0, :, 0, 0], [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225], rtol=1e-6)


def test_inferencia_coincide_con_lo_esperado(clf, esperado):
    """Prueba de regresión: el artefacto entrega las mismas clases que al publicarlo."""
    assert esperado["modelo_version"] == clf.version
    for e in esperado["imagenes"]:
        with Image.open(EJEMPLOS / "validas" / e["archivo"]) as im:
            r = clf.predict(im)
        assert r["clase"] == e["clase_predicha"], e["archivo"]
        assert abs(r["confianza"] - e["confianza"]) < 1e-3
        assert 0 <= r["confianza"] <= 1
        assert sum(t["probabilidad"] for t in r["top"]) <= 1.0001


def test_mayoria_de_ejemplos_correctos(esperado):
    correctas = sum(e["correcta"] for e in esperado["imagenes"])
    assert correctas >= len(esperado["imagenes"]) - 1


def test_lote_equivale_a_imagenes_individuales(clf, esperado):
    from app.inference import resize_rgb
    imgs = [resize_rgb(Image.open(EJEMPLOS / "validas" / e["archivo"]), 224) for e in esperado["imagenes"][:4]]
    lote = softmax(clf.logits(normalize(np.stack(imgs), clf.mean, clf.std)))
    for i, im in enumerate(imgs):
        uno = softmax(clf.logits(normalize(im[None], clf.mean, clf.std)))[0]
        np.testing.assert_allclose(lote[i], uno, atol=1e-4)


def test_inferencia_determinista(clf, esperado):
    with Image.open(EJEMPLOS / "validas" / esperado["imagenes"][0]["archivo"]) as im:
        a, b = clf.predict(im), clf.predict(im)
    assert a["clase"] == b["clase"] and a["confianza"] == b["confianza"]
