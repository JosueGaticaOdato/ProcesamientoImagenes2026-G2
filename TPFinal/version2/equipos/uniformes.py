"""Aprende y clasifica uniformes a partir del color central de las camisetas. Usa OpenCV para convertir colores a CIELAB y NumPy para calcular medianas y distancias."""
import cv2
import numpy as np


def color_central(rgb):
    if rgb is None or min(rgb.shape[:2]) < 12:
        return None
    alto, ancho = rgb.shape[:2]
    centro = rgb[alto // 8:alto - alto // 8, ancho // 5:ancho - ancho // 5]
    lab = cv2.cvtColor(centro, cv2.COLOR_RGB2LAB)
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

    def clasificar(self, rgb, shorts=None):
        color = color_central(np.asarray(rgb)) if rgb is not None else None
        return self.clasificar_color(color)

    def clasificar_color(self, color):
        """Clasifica una mediana CIELAB ya calculada."""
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
