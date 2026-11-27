"""Anclajes de cancha anotados por video, en coordenadas normalizadas."""
import hashlib
import json
from pathlib import Path


def cargar_referencias(video, calibracion=None):
    if calibracion:
        datos = json.loads(Path(calibracion).read_text(encoding='utf-8-sig'))
        return sorted(datos['referencias'], key=lambda fila: fila['segundo'])
    ruta = Path(video)
    if not ruta.is_file():
        return []
    with ruta.open('rb') as archivo:
        huella = hashlib.sha256(archivo.read(65536)).hexdigest()
    presets = Path(__file__).resolve().parents[1].joinpath('referencias_cancha.json')
    return json.loads(presets.read_text(encoding='utf-8-sig')).get(huella, [])
