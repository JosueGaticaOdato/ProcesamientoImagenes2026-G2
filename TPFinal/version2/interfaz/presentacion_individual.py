"""Presentacion del jugador y mapa, compartida entre la vista y el MP4."""
import cv2
import numpy as np


def resaltar_jugador(frame, jugador, nombre=None):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    imagen = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    if jugador is None:
        return imagen
    x1, y1, x2, y2 = map(round, jugador['box'])
    alto, ancho = frame.shape[:2]
    x1, x2 = max(0, x1), min(ancho, x2)
    y1, y2 = max(0, y1), min(alto, y2)
    if x2 > x1 and y2 > y1:
        temporal = jugador.get('posicion_anterior', False)
        if not temporal:
            imagen[y1:y2, x1:x2] = frame[y1:y2, x1:x2]
        color = (40, 190, 255) if temporal else (70, 225, 125)
        cv2.rectangle(imagen, (x1, y1), (x2-1, y2-1), color, 2, cv2.LINE_AA)
    return imagen


def agregar_mapa(imagen, lienzo):
    alto, ancho = imagen.shape[:2]
    ancho_mapa = min(round(ancho * .25), 480)
    alto_mapa = max(1, round(ancho_mapa * lienzo.shape[0] / lienzo.shape[1]))
    margen = min(12, alto // 30, ancho // 30)
    if ancho_mapa and alto_mapa + margen <= alto:
        imagen[margen:margen + alto_mapa, margen:margen + ancho_mapa] = cv2.resize(
            lienzo, (ancho_mapa, alto_mapa), interpolation=cv2.INTER_AREA)
