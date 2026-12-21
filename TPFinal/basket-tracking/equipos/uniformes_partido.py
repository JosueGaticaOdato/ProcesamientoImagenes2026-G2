"""Clasifica camisetas con reglas de color calibradas para el partido de referencia. Usa OpenCV para analizar HSV y NumPy para calcular proporciones de pixeles."""
import cv2
import numpy as np


def clasificar_uniforme_azul_blanco(camiseta, devolver_confianza=False, shorts=None):
    """Reglas de color calibradas para azul, blanco y gris en este video."""
    hsv = cv2.cvtColor(np.asarray(camiseta), cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    azul = float(np.mean((h >= 90) & (h <= 140) & (s > 60) & (v > 30)))
    blanco = float(np.mean((s < 60) & (v > 140)))
    gris = float(np.mean((s < 60) & (v >= 45) & (v <= 140)))
    brillo = float(np.median(v))
    equipo, fuerte = None, False
    if blanco > .30 and gris < .22 and brillo > 120:
        equipo, fuerte = 1, True
    elif azul > .08:
        equipo, fuerte = 0, True
    elif gris > .24 and blanco < .20 and brillo > 45:
        equipo, fuerte = 2, True
    elif 30 < brillo < 120 and blanco < .25 and gris < .22:
        equipo = 0
    if shorts is not None and equipo in (0, 1):
        _, ss, vv = cv2.split(cv2.cvtColor(shorts, cv2.COLOR_BGR2HSV))
        brillo_short = float(np.median(vv))
        blanco_short = float(np.mean((ss < 70) & (vv > 140)))
        # En este partido ambos equipos llevan camiseta y shorts del mismo tono.
        # Brazos claros sobre remera negra no deben convertir a un entrenador en B.
        if (equipo == 1 and brillo_short < 90) or (
                equipo == 0 and brillo_short > 120 and blanco_short > .35):
            equipo, fuerte = None, False
    return (equipo, fuerte) if devolver_confianza else equipo

def uniforme_blanco_central(frame, box):
    """Corrobora blanco en dos zonas centrales, evitando el fondo lateral."""
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    persona = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if min(persona.shape[:2]) < 24:
        return False
    alto, ancho = persona.shape[:2]
    centro = persona[:, round(.26 * ancho):round(.74 * ancho)]
    hsv = cv2.cvtColor(centro, cv2.COLOR_BGR2HSV)
    torso = hsv[round(.22 * alto):round(.48 * alto)]
    short = hsv[round(.48 * alto):round(.69 * alto)]
    def colores(region):
        h, s, v = cv2.split(region)
        return (float(np.mean((s < 65) & (v > 133))),
                float(np.mean((h >= 90) & (h <= 140) & (s > 60))))
    blanco_torso, azul_torso = colores(torso)
    blanco_short, azul_short = colores(short)
    return (blanco_torso >= .30 and blanco_torso >= 2.5 * azul_torso
            and blanco_short >= .25 and azul_short <= .035)
