"""
Configuración del servicio por variables de entorno (ver .env.example).

No hay secretos en el repositorio: la clave API es opcional y solo se lee del
entorno. Si no se define, el servicio funciona sin autenticación (uso local).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Lee un .env simple (CLAVE=valor) sin sobrescribir variables ya definidas."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class Settings:
    modelo_version: str = "1.0.0"
    modelos_dir: Path = ROOT / "modelos"
    max_mb: float = 5.0
    lado_min_px: int = 32
    lado_max_px: int = 6000
    umbral_revision: float = 0.90
    hilos: int = 4
    api_key: str | None = field(default=None, repr=False)
    log_path: Path = ROOT / "logs" / "servicio.log"

    @property
    def modelo_dir(self) -> Path:
        return self.modelos_dir / self.modelo_version

    @property
    def max_bytes(self) -> int:
        return int(self.max_mb * 1024 * 1024)


def get_settings() -> Settings:
    _load_dotenv()
    e = os.environ.get
    return Settings(
        modelo_version=e("MODELO_VERSION", "1.0.0"),
        modelos_dir=Path(e("MODELOS_DIR", str(ROOT / "modelos"))),
        max_mb=float(e("MAX_MB", "5")),
        lado_min_px=int(e("LADO_MIN_PX", "32")),
        lado_max_px=int(e("LADO_MAX_PX", "6000")),
        umbral_revision=float(e("UMBRAL_REVISION", "0.90")),
        hilos=int(e("ORT_HILOS", "4")),
        api_key=e("API_KEY") or None,
        log_path=Path(e("LOG_PATH", str(ROOT / "logs" / "servicio.log"))),
    )
