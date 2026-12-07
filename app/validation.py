"""
Validación de la imagen recibida: tipo, extensión, tamaño, formato real y dimensiones.

El formato se comprueba leyendo el contenido con Pillow, no solo el nombre o el
tipo declarado: un texto renombrado a .jpg se rechaza igual.
"""
from __future__ import annotations

from io import BytesIO
from pathlib import Path

from PIL import Image

from .config import Settings

EXTENSIONES = {".jpg", ".jpeg", ".png"}
TIPOS = {"image/jpeg", "image/jpg", "image/png", "application/octet-stream"}
FORMATOS = {"JPEG", "PNG"}


class ErrorEntrada(Exception):
    def __init__(self, status: int, codigo: str, detalle: str):
        super().__init__(detalle)
        self.status, self.codigo, self.detalle = status, codigo, detalle


def validar_imagen(datos: bytes, nombre: str | None, tipo: str | None, s: Settings) -> Image.Image:
    if not datos:
        raise ErrorEntrada(400, "archivo_vacio", "El archivo está vacío.")
    if len(datos) > s.max_bytes:
        raise ErrorEntrada(413, "archivo_demasiado_grande", f"El archivo supera el máximo de {s.max_mb:g} MB.")
    ext = Path(nombre or "").suffix.lower()
    if ext not in EXTENSIONES:
        raise ErrorEntrada(415, "extension_no_permitida",
                           f"Extensión '{ext or 'sin extensión'}' no permitida. Use .jpg, .jpeg o .png.")
    if (tipo or "").split(";")[0].strip().lower() not in TIPOS:
        raise ErrorEntrada(415, "tipo_no_permitido", f"Tipo de contenido '{tipo}' no permitido. Use image/jpeg o image/png.")
    try:
        with Image.open(BytesIO(datos)) as im:
            formato, (ancho, alto) = im.format, im.size
            im.verify()
    except Image.DecompressionBombError:
        raise ErrorEntrada(413, "dimensiones_excesivas", "La imagen tiene demasiados píxeles.") from None
    except Exception:
        raise ErrorEntrada(422, "imagen_invalida", "El archivo no es una imagen válida o está dañado.") from None
    if formato not in FORMATOS:
        raise ErrorEntrada(415, "formato_no_permitido", f"Formato real '{formato}' no permitido. Use JPEG o PNG.")
    if min(ancho, alto) < s.lado_min_px:
        raise ErrorEntrada(422, "imagen_muy_pequena",
                           f"La imagen mide {ancho}x{alto} px; el mínimo es {s.lado_min_px} px por lado.")
    if max(ancho, alto) > s.lado_max_px:
        raise ErrorEntrada(413, "dimensiones_excesivas",
                           f"La imagen mide {ancho}x{alto} px; el máximo es {s.lado_max_px} px por lado.")
    img = Image.open(BytesIO(datos))
    try:
        img.load()  # detecta archivos truncados que verify() no siempre ve
    except Exception:
        raise ErrorEntrada(422, "imagen_invalida", "La imagen está incompleta o dañada.") from None
    return img
