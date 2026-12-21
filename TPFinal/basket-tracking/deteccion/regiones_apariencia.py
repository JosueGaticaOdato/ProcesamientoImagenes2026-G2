"""Extrae recortes de cuerpo, cabeza, torso, pantalon, medias y calzado y calcula descriptores visuales. Usa OpenCV, NumPy y Pillow para procesar imagen, color y textura."""
import cv2
import numpy as np
from PIL import Image


def recortes_inferiores(persona, pies_visibles=True):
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
    return {nombre: zona for nombre, zona in zonas.items()
            if min(zona.shape[:2]) >= 9
            and cv2.Laplacian(cv2.cvtColor(zona, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() >= 9}

def recortes_persona(frame, box, incluir_inferior=False):
    """Extrae regiones por proporciones de la caja en el video original."""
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
    salida = {}
    for nombre, (xa, xb, ya, yb) in zonas.items():
        recorte = persona[int(ya * alto):int(yb * alto), int(xa * ancho):int(xb * ancho)]
        if recorte.size and min(recorte.shape[:2]) >= (24 if nombre == 'cabeza' else 16):
            if nombre == 'shorts' or cv2.Laplacian(cv2.cvtColor(recorte, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var() >= 15:
                salida[nombre] = recorte.copy()
    if incluir_inferior:
        salida.update(recortes_inferiores(persona, pies_visibles=y2 < h - 2))
    return salida

def imagen_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

def descriptor_rapido(bgr):
    """Combina color y textura para comparar recortes entre cuadros."""
    """Color y textura por franjas, sin ejecutar una red por cada parte."""
    bloques = []
    for franja in np.array_split(bgr, 3, axis=0):
        hsv = cv2.cvtColor(franja, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [12, 4], [0, 180, 0, 256]).ravel()
        brillo = cv2.calcHist([hsv], [2], None, [8], [0, 256]).ravel()
        gris = cv2.resize(cv2.cvtColor(franja, cv2.COLOR_BGR2GRAY), (8, 8))
        textura = np.abs(cv2.Laplacian(gris, cv2.CV_32F)).ravel()
        for vector in (hist, brillo, textura):
            bloques.append(vector / max(float(np.linalg.norm(vector)), 1e-8))
    vector = np.concatenate(bloques).astype(np.float32)
    return vector / max(float(np.linalg.norm(vector)), 1e-8)

def detalles_inferiores(persona, pies_visibles=True):
    return {n: descriptor_rapido(r) for n, r in recortes_inferiores(persona, pies_visibles).items()}

def similitud_inferior(galeria, actual):
    """Comparar partes de la misma vista y omitir regiones que no se ven."""
    puntuaciones = []
    for vista in galeria:
        comunes = vista.keys() & actual.keys()
        if len(comunes) < 2 or not comunes.intersection({'medias', 'zapatillas'}):
            continue
        pesos = {'short_lateral': .25, 'medias': .30, 'zapatillas': .45}
        puntos = sum(pesos[n] * float(vista[n] @ actual[n]) for n in comunes)
        puntuaciones.append(puntos / sum(pesos[n] for n in comunes))
    return max(puntuaciones, default=None)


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

    rgb = cv2.cvtColor(
        recorte,
        cv2.COLOR_BGR2RGB
    )

    return Image.fromarray(rgb)
