"""Aprende y clasifica uniformes a partir del color central de las camisetas. Usa OpenCV para convertir colores a CIELAB y NumPy para calcular medianas y distancias."""
import cv2
import numpy as np

from deteccion.mascara_apariencia import pesos_apariencia


def color_central(bgr, *, fondo=None):
    if bgr is None or min(bgr.shape[:2]) < 12:
        return None
    alto, ancho = bgr.shape[:2]
    corte = np.s_[alto // 8:alto - alto // 8, ancho // 5:ancho - ancho // 5]
    lab = cv2.cvtColor(bgr[corte], cv2.COLOR_BGR2LAB)
    if fondo is not None:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        validos = pesos_apariencia(hsv, fondo)[corte] > 0.
        if validos.sum() >= .45 * validos.size:
            lab = lab[validos]
    return np.median(lab.reshape(-1, 3), axis=0).astype(np.float32)


class UniformesVideo:
    def __init__(self, centros=None):
        self.centros = None if centros is None else np.asarray(centros, dtype=np.float32)

    @classmethod
    def aprender(cls, colores):
        if len(colores) < 12:
            return cls()
        muestras = np.asarray(colores, dtype=np.float32)
        criterios = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 40, .25)
        _, etiquetas, centros = cv2.kmeans(muestras, 2, None, criterios, 5, cv2.KMEANS_PP_CENTERS)
        if np.linalg.norm(centros[0] - centros[1]) < 30 or np.bincount(etiquetas.ravel()).min() < .16 * len(muestras):
            return cls()
        return cls(sorted(centros, key=lambda centro: tuple(centro)))

    def clasificar(self, bgr, shorts=None, *, fondo=None):
        color = color_central(bgr, fondo=fondo)
        if color is None or self.centros is None:
            return None, False
        distancias = np.linalg.norm(self.centros - color, axis=1)
        equipo = int(np.argmin(distancias))
        mejor, otro = distancias[equipo], distancias[1 - equipo]
        if mejor > 49 or otro - mejor < 12:
            return None, False
        # Los shorts pueden variar incluso dentro del mismo uniforme. La
        # clasificación principal se aprende solo de la camiseta.
        return equipo, bool(mejor <= 38 and otro - mejor >= 19)
