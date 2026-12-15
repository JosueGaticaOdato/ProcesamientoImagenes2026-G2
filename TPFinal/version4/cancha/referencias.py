"""Carga referencias de calibracion asociadas a un video. Usa JSON y pathlib para leer configuracion, OpenCV para imagenes y NumPy para coordenadas."""
import hashlib
import json
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from cancha.homografia import ProyeccionCancha


def cargar_referencias(video, calibracion=None):
    if calibracion:
        datos = json.loads(Path(calibracion).read_text(encoding='utf-8-sig'))
        return validar_referencias(datos)
    ruta = Path(video)
    if not ruta.is_file():
        return []
    with ruta.open('rb') as archivo:
        huella = hashlib.sha256(archivo.read(65536)).hexdigest()
    presets = Path(__file__).resolve().parents[1].joinpath('referencias_cancha.json')
    return json.loads(presets.read_text(encoding='utf-8-sig')).get(huella, [])


def validar_referencias(datos):
    """Valida el formato comun de las referencias de calibracion de CLI y web."""
    referencias = datos.get('referencias') if isinstance(datos, dict) else None
    if not isinstance(referencias, list) or not referencias:
        raise ValueError('La calibración debe incluir una lista de referencias.')
    for fila in referencias:
        if not isinstance(fila, dict):
            raise ValueError('Cada referencia debe indicar segundo, sector y puntos.')
        segundo, sector, puntos = (fila.get(campo) for campo in ('segundo', 'sector', 'puntos'))
        if (type(segundo) not in (int, float) or segundo < 0 or not isfinite(segundo)
                or not isinstance(sector, str) or sector not in ProyeccionCancha.zonas
                or not isinstance(puntos, list) or len(puntos) != 4
                or any(not isinstance(p, list) or len(p) != 2 or
                       any(type(v) not in (int, float) or not 0 <= v <= 1 for v in p) for p in puntos)):
            raise ValueError('Revisá el segundo, el sector y los cuatro puntos normalizados de cada referencia.')
    return sorted(referencias, key=lambda fila: fila['segundo'])


def recuperar_calibracion(video, fps, segundo, imagen, cajas, referencias, excluir_inferior):
    """Busca una referencia compatible y propágala por cuadros intermedios si hace falta."""
    destino = max(0, round(segundo * fps))
    cercanas = sorted(referencias, key=lambda r: abs(r['segundo'] * fps - destino))[:2]
    captura = cv2.VideoCapture(str(video))
    try:
        for referencia in cercanas:
            origen = round(referencia['segundo'] * fps)
            captura.set(cv2.CAP_PROP_POS_FRAMES, origen)
            ok, ancla = captura.read()
            if not ok:
                continue
            proyeccion = ProyeccionCancha(excluir_inferior=excluir_inferior)
            alto, ancho = ancla.shape[:2]
            puntos = np.float32(referencia['puntos']) * [ancho, alto]
            if not proyeccion.calibrar(ancla, puntos, [], referencia['sector']):
                continue
            calibracion = proyeccion.actualizar(imagen, cajas)
            if calibracion is None and origen != destino:
                sentido = 1 if origen < destino else -1
                paso = max(1, round(fps / 15))
                ultimo_valido = origen
                ultimo_anclaje = origen
                anterior = gris_reducido(ancla)
                for indice in range(origen + sentido, destino, sentido):
                    if sentido < 0:
                        if (origen - indice) % paso:
                            continue
                        captura.set(cv2.CAP_PROP_POS_FRAMES, indice)
                    elif (indice - origen) % paso:
                        if not captura.grab():
                            break
                        continue
                    ok, intermedio = captura.read()
                    if not ok:
                        break
                    actual = gris_reducido(intermedio)
                    if cv2.mean(cv2.absdiff(actual, anterior))[0] > 35.:
                        break
                    anterior = actual
                    pose = proyeccion.actualizar(intermedio, [])
                    if pose is not None:
                        ultimo_valido = indice
                        if abs(indice - ultimo_anclaje) >= round(fps / 2):
                            transformacion = np.linalg.solve(pose.matriz, proyeccion.homografia)
                            puntos = cv2.perspectiveTransform(proyeccion.poligono[None], transformacion)[0]
                            if proyeccion.calibrar(intermedio, puntos, [], referencia['sector']):
                                ultimo_anclaje = indice
                    elif abs(indice - ultimo_valido) > round(fps / 2):
                        break
                else:
                    if cv2.mean(cv2.absdiff(gris_reducido(imagen), anterior))[0] <= 35.:
                        calibracion = proyeccion.actualizar(imagen, cajas)
            if calibracion is not None:
                return proyeccion, calibracion
    finally:
        captura.release()
    return None


def gris_reducido(imagen):
    """Resume la imagen para detectar una discontinuidad entre cuadros cercanos."""
    return cv2.cvtColor(cv2.resize(imagen, (160, 90)), cv2.COLOR_BGR2GRAY)
