"""Comparaciones de distribuciones HSV independientes del orden de los colores."""

import cv2
import numpy as np


def afinidad_bhattacharyya(a, b):
    """Coeficiente de Bhattacharyya para histogramas L1 normalizados."""
    return float(np.sqrt(a * b).sum())


def diferencia_paletas(a, b):
    """Distancia de transporte entre dos paletas con masas de color comparables."""
    if a is None or b is None:
        return 0.
    costo, _, _ = cv2.EMD(a, b, cv2.DIST_L2)
    return float(min(1., costo))
