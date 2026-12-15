"""Descriptor espacial HSV, momentos de color y textura LBP sobre V."""

import cv2
import numpy as np

from deteccion.color_apariencia import histograma_hs, histograma_ponderado, momentos_hsv, paleta_hsv
from deteccion.mascara_apariencia import pesos_apariencia


VECINOS_LBP = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
NUCLEO_LBP = np.ones((3, 3), np.uint8)
DIMENSION_FRANJA = 12 * 4 + 8 + 10 + 10


def hsv_reducido(bgr):
    """Acota el costo por región, conservando la relación de aspecto."""
    alto, ancho = bgr.shape[:2]
    escala = min(1., 36 / ancho, 54 / alto)
    reducido = (cv2.resize(bgr, (max(3, round(ancho * escala)), max(3, round(alto * escala))),
                           interpolation=cv2.INTER_AREA) if escala < 1. else bgr)
    return cv2.cvtColor(reducido, cv2.COLOR_BGR2HSV)


def textura_lbp(valor, pesos):
    """LBP uniforme de ocho vecinos. El último bin reúne patrones no uniformes."""
    alto, ancho = valor.shape
    if min(alto, ancho) < 3:
        return np.zeros(10, dtype=np.float32)
    centro = valor[1:-1, 1:-1]
    bits = np.stack([valor[y:y + alto - 2, x:x + ancho - 2] >= centro for y, x in VECINOS_LBP])
    transiciones = np.count_nonzero(bits != np.roll(bits, 1, axis=0), axis=0)
    bins = np.where(transiciones <= 2, np.count_nonzero(bits, axis=0), 9)
    validos = cv2.erode((pesos > 0).astype(np.uint8), NUCLEO_LBP)[1:-1, 1:-1]
    return histograma_ponderado(bins, pesos[1:-1, 1:-1] * validos, 10)


def normalizar(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def descriptor_espacial(hsv, fondo):
    bloques = []
    for franja in np.array_split(hsv, 3, axis=0):
        # El tamaño mínimo de los recortes normales garantiza tres franjas.
        if not franja.size:
            bloques.append(np.zeros(DIMENSION_FRANJA, dtype=np.float32))
            continue
        pesos = pesos_apariencia(franja, fondo)
        valor = franja[..., 2]
        tono_saturacion = histograma_hs(franja, pesos)
        brillo = histograma_ponderado(valor // 32, pesos, 8)
        textura = textura_lbp(valor, pesos)
        momentos = momentos_hsv(franja, pesos)
        bloques.extend((.63 * np.sqrt(tono_saturacion), .39 * np.sqrt(brillo),
                        .23 * normalizar(momentos), .41 * np.sqrt(textura)))
    return normalizar(np.concatenate(bloques).astype(np.float32))


def descriptor_rapido(bgr, fondo=None):
    """Une tres franjas horizontales con máscara y textura propias."""
    return descriptor_espacial(hsv_reducido(bgr), fondo)


def apariencia_camiseta(bgr, fondo=None):
    """Reutiliza HSV reducido para el descriptor, histograma y colores dominantes."""
    hsv = hsv_reducido(bgr)
    pesos = pesos_apariencia(hsv, fondo)
    return descriptor_espacial(hsv, fondo), histograma_hs(hsv, pesos, (18, 8)), paleta_hsv(hsv, pesos)
