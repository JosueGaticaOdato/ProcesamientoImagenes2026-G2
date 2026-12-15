"""Estima la region de parquet y verifica si las detecciones apoyan sobre la cancha. Usa OpenCV para mascaras HSV y contornos, y NumPy para coordenadas."""
import cv2
import numpy as np


def obtener_contorno_cancha(frame):
    """Aproxima el área de juego a partir de la madera y las líneas visibles."""
    alto, ancho = frame.shape[:2]
    escala = 480.0 / ancho
    mini = cv2.resize(frame, (480, max(1, round(alto * escala))))
    h, w = mini.shape[:2]
    hsv = cv2.cvtColor(mini, cv2.COLOR_BGR2HSV)
    # En este partido el parquet es anaranjado. Excluir saturaciones/brillos
    # extremos reduce la captura de publicidad, tribunas y zonas rojas.
    madera = cv2.inRange(hsv, np.array([5, 28, 65]), np.array([38, 205, 250]))
    roi = np.zeros_like(madera)
    roi[int(h*.30):int(h*.88), :] = 255
    madera = cv2.bitwise_and(madera, roi)
    madera = cv2.morphologyEx(madera, cv2.MORPH_CLOSE,
                              cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9)))
    contornos, _ = cv2.findContours(madera, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    c = max(contornos, key=cv2.contourArea)
    area = cv2.contourArea(c)
    if area < h*w*.08:
        return None
    # El mayor componente a veces tiene entrantes por jugadores y publicidad.
    # Tomar su envolvente convexa y el rectángulo rotado da cuatro vértices
    # estables, aunque representa una aproximación al área visible de parquet.
    hull = cv2.convexHull(c)
    rect = cv2.minAreaRect(hull)
    puntos = cv2.boxPoints(rect).astype(np.float32) / escala
    return puntos.reshape(-1, 1, 2)

def parche_bajo_pies(frame, box):
    """Recorta una muestra inmediatamente debajo del apoyo estimado."""
    x1, y1, x2, y2 = map(int, box)
    alto, ancho = frame.shape[:2]
    centro = (x1 + x2) // 2
    radio = max(6, min(20, (x2 - x1) // 3))
    ya, yb = max(0, y2 + 2), min(alto, y2 + max(8, (y2 - y1) // 12))
    xa, xb = max(0, centro - radio), min(ancho, centro + radio)
    return frame[ya:yb, xa:xb] if ya < yb and xa < xb else None


def pies_sobre_piso(frame, box):
    """Comprobar debajo de los pies: parquet o pintura roja de esta cancha."""
    parche = parche_bajo_pies(frame, box)
    if parche is None:
        return False
    h, s, v = cv2.split(cv2.cvtColor(parche, cv2.COLOR_BGR2HSV))
    madera = (h >= 8) & (h <= 40) & (s >= 20) & (s <= 180) & (v >= 75)
    pintura = ((h <= 10) | (h >= 170)) & (s >= 90) & (v >= 70)
    return float(np.mean(madera | pintura)) >= .20
