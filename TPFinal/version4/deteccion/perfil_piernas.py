"""Caracteriza la distribución vertical de color de piernas y calzado."""

import cv2
import numpy as np


FRANJAS = 4
PESO_LAB = np.array([.65, 1., 1.], dtype=np.float32)


def recorte_inferior(frame, caja, desde, hasta, alto_minimo):
    x1, y1, x2, y2 = map(int, caja)
    alto, ancho = y2 - y1, x2 - x1
    if alto < alto_minimo or ancho < 30 or y1 < 0 or y2 >= frame.shape[0] - 2 or x1 < 0 or x2 > frame.shape[1]:
        return None
    return frame[y1 + round(desde * alto):y1 + round(hasta * alto), x1:x2]


def primer_plano_lab(recorte):
    """Estima el fondo por fila cuando los dos bordes muestran colores similares."""
    lab = cv2.cvtColor(recorte, cv2.COLOR_BGR2LAB).astype(np.float32)
    borde = max(3, round(.12 * lab.shape[1]))
    izquierda = np.median(lab[:, :borde], axis=1)
    derecha = np.median(lab[:, -borde:], axis=1)
    fondo_coherente = np.linalg.norm((izquierda - derecha) * PESO_LAB, axis=1) < 16
    centro = lab[:, borde:-borde]
    fondo = ((izquierda + derecha) * .5)[:, None, :]
    contraste = np.linalg.norm((centro - fondo) * PESO_LAB, axis=2)
    return centro, (contraste >= 17) & fondo_coherente[:, None]


def mediana_primer_plano(centro, mascara):
    if np.mean(mascara.any(axis=1)) >= .60 and .16 <= mascara.mean() <= .75:
        return np.median(centro[mascara], axis=0)
    return None


def perfil_piernas(frame, caja):
    """Devuelve las medianas CIELAB de franjas con piernas separables del piso."""
    recorte = recorte_inferior(frame, caja, .58, .90, 90)
    if recorte is None:
        return None
    centro, mascara = primer_plano_lab(recorte)
    perfil = np.full((FRANJAS, 3), np.nan, dtype=np.float32)
    for indice, filas in enumerate(np.array_split(np.arange(len(recorte)), FRANJAS)):
        mediana = mediana_primer_plano(centro[filas], mascara[filas])
        if mediana is not None:
            perfil[indice] = mediana
    return perfil if np.isfinite(perfil[:, 0]).sum() >= 3 else None


def color_zapatillas(frame, caja):
    """Estima el color del calzado en la franja inferior, debajo del recorte de medias."""
    recorte = recorte_inferior(frame, caja, .91, .985, 125)
    if recorte is None:
        return None
    return mediana_primer_plano(*primer_plano_lab(recorte))


def distancia_calzado(referencia, actual):
    return float(np.linalg.norm((referencia - actual) * PESO_LAB))

def distancia_perfiles(referencia, actual):
    """Mide diferencias locales de color y exige tres franjas comparables."""
    if referencia is None or actual is None:
        return None
    comunes = np.isfinite(referencia[:, 0]) & np.isfinite(actual[:, 0])
    if comunes.sum() < 3:
        return None
    distancia = np.linalg.norm((referencia[comunes] - actual[comunes]) * PESO_LAB, axis=1)
    # Un cambio visible de una prenda corta puede estar concentrado en una franja.
    return float(.65 * np.sort(distancia)[-2:].mean() + .35 * distancia.mean())
