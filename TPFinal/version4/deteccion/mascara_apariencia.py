"""Pondera el centro de los recortes y descarta fondo local en su periferia."""

from functools import lru_cache

import cv2
import numpy as np

from cancha.deteccion_piso import parche_bajo_pies


def diferencia_tono(tono, referencia):
    """Distancia angular en la escala 0–179 de HSV de OpenCV."""
    return np.abs((tono.astype(np.float32) - referencia + 90.) % 180. - 90.)


def similar_al_fondo(hsv, centro):
    return ((diferencia_tono(hsv[..., 0], centro[0]) <= 9.)
            & (np.abs(hsv[..., 1].astype(np.float32) - centro[1]) <= 35.)
            & (np.abs(hsv[..., 2].astype(np.float32) - centro[2]) <= 40.))


def estimar_fondo_hsv(frame, caja, cancha):
    """Muestrea el piso bajo los pies si el contorno respalda la estimación."""
    if cancha is None:
        return None
    x1, _, x2, y2 = map(float, caja)
    apoyo = ((x1 + x2) / 2, y2 + 3.)
    if cv2.pointPolygonTest(cancha, apoyo, False) < 0:
        return None
    parche = parche_bajo_pies(frame, caja)
    if parche is None or parche.size < 90:
        return None
    hsv = cv2.cvtColor(parche, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    coloridos = hsv[hsv[:, 1] >= 34]
    if len(coloridos) < .60 * len(hsv):
        return None
    angulo = coloridos[:, 0].astype(np.float32) * (np.pi / 90.)
    tono = (np.arctan2(np.sin(angulo).mean(), np.cos(angulo).mean()) * (90. / np.pi)) % 180.
    s, v = np.median(coloridos[:, 1:], axis=0)
    fondo = np.array([tono, s, v], dtype=np.float32)
    return fondo if np.mean(similar_al_fondo(hsv, fondo)) >= .65 else None


@lru_cache(maxsize=512)
def pesos_elipticos(alto, ancho):
    """Una elipse suave por región preserva el centro ante bordes contaminados."""
    x = (np.arange(ancho, dtype=np.float32) + .5) * (2. / ancho) - 1.
    y = (np.arange(alto, dtype=np.float32) + .5) * (2. / alto) - 1.
    return np.maximum(0., 1. - x[None, :] ** 2 - .45 * y[:, None] ** 2)


def pesos_apariencia(hsv, fondo=None, *, mascara=None):
    pesos = pesos_elipticos(*hsv.shape[:2])
    if mascara is not None:
        return np.where(mascara, pesos, 0.)
    if fondo is None:
        return pesos
    # Proteger el centro incluso si la ropa coincide con el color del piso.
    descartados = similar_al_fondo(hsv, fondo) & (pesos < .60)
    return np.where(descartados, 0., pesos)
