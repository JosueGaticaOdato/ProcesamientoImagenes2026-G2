"""Descriptor espacial HSV, momentos de color y textura LBP sobre V."""

import cv2
import numpy as np

from deteccion.color_apariencia import histograma_hs, histograma_ponderado, momentos_hsv, paleta_hsv
from deteccion.mascara_apariencia import pesos_apariencia


VECINOS_LBP = ((0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0), (1, 0))
NUCLEO_LBP = np.ones((3, 3), np.uint8)
DIMENSION_FRANJA = 12 * 4 + 8 + 10 + 10


def tabla_lbp_uniforme():
    """Mapea c?digos de ocho bits a nueve patrones uniformes y uno residual."""
    codigos = np.arange(256, dtype=np.uint8)
    bits = (codigos[:, None] >> np.arange(8, dtype=np.uint8)) & 1
    transiciones = np.count_nonzero(bits != np.roll(bits, 1, axis=1), axis=1)
    return np.where(transiciones <= 2, bits.sum(axis=1), 9).astype(np.uint8)


BINES_LBP = tabla_lbp_uniforme()


def hsv_reducido(bgr, mascara=None):
    """Acota el costo por región, conservando la relación de aspecto."""
    alto, ancho = bgr.shape[:2]
    escala = min(1., 36 / ancho, 54 / alto)
    if escala >= 1.:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV), mascara
    tamano = max(3, round(ancho * escala)), max(3, round(alto * escala))
    if mascara is None:
        reducido = cv2.resize(bgr, tamano, interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(reducido, cv2.COLOR_BGR2HSV), None

    # Promediar solamente píxeles de persona: el antialiasing no debe mezclar el piso.
    validos = (mascara > 0).astype(np.float32)
    cobertura = cv2.resize(validos, tamano, interpolation=cv2.INTER_AREA)
    suma = cv2.resize(bgr * validos[..., None], tamano, interpolation=cv2.INTER_AREA)
    reducido = np.rint(suma / np.maximum(cobertura[..., None], 1e-8)).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(reducido, cv2.COLOR_BGR2HSV), cobertura >= .65


def textura_lbp(valor, pesos):
    """LBP uniforme de ocho vecinos. El último bin reúne patrones no uniformes."""
    alto, ancho = valor.shape
    if min(alto, ancho) < 3:
        return np.zeros(10, dtype=np.float32)
    centro = valor[1:-1, 1:-1]
    codigo = np.zeros(centro.shape, dtype=np.uint8)
    for i, (y, x) in enumerate(VECINOS_LBP):
        vecino = valor[y:y + alto - 2, x:x + ancho - 2]
        codigo |= np.left_shift(vecino >= centro, i, dtype=np.uint8)
    bins = BINES_LBP[codigo]
    validos = cv2.erode((pesos > 0).astype(np.uint8), NUCLEO_LBP)[1:-1, 1:-1]
    return histograma_ponderado(bins, pesos[1:-1, 1:-1] * validos, 10)


def normalizar(vector):
    return vector / max(float(np.linalg.norm(vector)), 1e-8)


def descriptor_espacial(hsv, fondo, franjas=3, *, mascara=None):
    bloques = []
    regiones = np.array_split(hsv, franjas, axis=0) if franjas > 1 else (hsv,)
    mascaras = (None,) * len(regiones) if mascara is None else np.array_split(mascara, len(regiones), axis=0)
    for franja, silueta in zip(regiones, mascaras):
        # El tamaño mínimo de los recortes normales garantiza tres franjas.
        if not franja.size:
            bloques.append(np.zeros(DIMENSION_FRANJA, dtype=np.float32))
            continue
        pesos = pesos_apariencia(franja, fondo, mascara=silueta)
        valor = franja[..., 2]
        tono_saturacion = histograma_hs(franja, pesos)
        brillo = histograma_ponderado(valor // 32, pesos, 8)
        textura = textura_lbp(valor, pesos)
        momentos = momentos_hsv(franja, pesos)
        bloques.extend((.63 * np.sqrt(tono_saturacion), .39 * np.sqrt(brillo),
                        .23 * normalizar(momentos), .41 * np.sqrt(textura)))
    return normalizar(np.concatenate(bloques).astype(np.float32))


def descriptor_rapido(bgr, fondo=None, *, franjas=3, mascara=None):
    """Describe el cuerpo por franjas o una parte ya localizada como una sola región."""
    hsv, mascara_reducida = hsv_reducido(bgr, mascara)
    return descriptor_espacial(hsv, fondo, franjas, mascara=mascara_reducida)


def apariencia_camiseta(bgr, fondo=None, *, mascara=None):
    """Reutiliza HSV reducido para el descriptor, histograma y colores dominantes."""
    hsv, mascara_reducida = hsv_reducido(bgr, mascara)
    pesos = pesos_apariencia(hsv, fondo, mascara=mascara_reducida)
    vector = descriptor_espacial(hsv, fondo, mascara=mascara_reducida)
    return vector, histograma_hs(hsv, pesos, (18, 8)), paleta_hsv(hsv, pesos)
