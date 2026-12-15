"""Distribucion de tono y saturacion de la camiseta."""
import cv2
import numpy as np

HSV_BINS = (18, 8)


def obtener_histograma_hsv(camiseta):
    """
    Obtiene la distribucion de colores
    de la camiseta en formato HSV.
    """

    if camiseta is None:
        return None

    hsv = cv2.cvtColor(
        camiseta,
        cv2.COLOR_BGR2HSV
    )

    histograma = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        list(HSV_BINS),
        [0, 180, 0, 256]
    )

    histograma = histograma.astype(np.float32)

    # Normalizar para que sume 1
    histograma /= max(
        float(np.sum(histograma)),
        1e-8
    )

    return histograma.flatten()
