"""Extrae recortes de cuerpo, cabeza, torso, pantalon, medias y calzado. Usa OpenCV y NumPy para elegir recortes utilizables."""
import cv2
import numpy as np


def zonas_inferiores(persona, pies_visibles):
    alto, ancho = persona.shape[:2]
    if alto < 64 or ancho < 24:
        return {}
    filas = persona[int(.48 * alto):int(.74 * alto)]
    lateral = np.hstack((filas[:, int(.08 * ancho):int(.38 * ancho)],
                         filas[:, int(.62 * ancho):int(.92 * ancho)]))
    zonas = {'short_lateral': lateral}
    if pies_visibles:
        zonas.update({
            'medias': persona[int(.75 * alto):int(.90 * alto)],
            'zapatillas': persona[int(.88 * alto):],
        })
    return zonas


def regiones_de_caja(frame, box, incluir_inferior=False):
    """Aplica los mismos limites a la imagen y a su mascara alineada."""
    x1, y1, x2, y2 = map(int, box)
    h, w = frame.shape[:2]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    persona = frame[y1:y2, x1:x2]
    if persona.size == 0:
        return {}
    alto, ancho = persona.shape[:2]
    zonas = {'cuerpo': (0, 1, 0, 1), 'cabeza': (.12, .88, 0, .22),
             'shorts': (.12, .88, .48, .76), 'dorsal': (.15, .85, .16, .63)}
    salida = {nombre: persona[int(ya * alto):int(yb * alto), int(xa * ancho):int(xb * ancho)]
              for nombre, (xa, xb, ya, yb) in zonas.items()}
    if incluir_inferior:
        salida.update(zonas_inferiores(persona, pies_visibles=y2 < h - 2))
    return salida


def recortes_persona(frame, box, incluir_inferior=False):
    """Extrae regiones con resolución y contraste suficientes."""
    salida = {}
    for nombre, recorte in regiones_de_caja(frame, box, incluir_inferior).items():
        inferior = nombre in ('short_lateral', 'medias', 'zapatillas')
        lado_minimo = 9 if inferior else 24 if nombre == 'cabeza' else 16
        if min(recorte.shape[:2]) < lado_minimo:
            continue
        contraste = 9 if inferior else 15
        if nombre == 'shorts' or cv2.Laplacian(cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() >= contraste:
            salida[nombre] = recorte if inferior else recorte.copy()
    return salida


def recortar_camiseta(frame, box):
    """
    Obtiene la zona del torso de una persona
    para analizar su camiseta.
    """

    x1, y1, x2, y2 = map(int, box)

    ancho = x2 - x1
    alto = y2 - y1

    if ancho < 15 or alto < 45:
        return None

    xa = max(0, int(x1 + ancho * 0.20))
    xb = min(frame.shape[1], int(x1 + ancho * 0.80))

    ya = max(0, int(y1 + alto * 0.18))
    yb = min(frame.shape[0], int(y1 + alto * 0.55))

    recorte = frame[ya:yb, xa:xb]

    if recorte.size == 0:
        return None

    return recorte.copy()
