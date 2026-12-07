import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

EJEMPLOS = ROOT / "ejemplos"
VERSION = "1.0.0"
MODEL_DIR = ROOT / "modelos" / VERSION


@pytest.fixture(scope="session")
def esperado():
    return json.loads((EJEMPLOS / "esperado.json").read_text(encoding="utf-8"))


def make_settings(tmp_path, **kw):
    return Settings(modelo_version=VERSION, modelos_dir=ROOT / "modelos", log_path=tmp_path / "servicio.log", **kw)


@pytest.fixture
def settings(tmp_path):
    return make_settings(tmp_path)


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings)) as c:
        yield c
