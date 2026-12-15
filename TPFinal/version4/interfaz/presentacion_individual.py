"""Dibuja al jugador seleccionado y los elementos de su vista. Usa OpenCV y NumPy para componer imagenes y Pillow para rotulos con fuentes."""
import cv2
import numpy as np
from functools import lru_cache
from PIL import Image, ImageDraw, ImageFont


@lru_cache(maxsize=64)
def rotulo(nombre):
    for archivo in ('arial.ttf', 'DejaVuSans.ttf'):
        try:
            fuente = ImageFont.truetype(archivo, 20)
            break
        except OSError:
            continue
    else:
        fuente = ImageFont.load_default()
    imagen = Image.new('RGB', (max(1, fuente.getbbox(nombre)[2]) + 16, 29), (18, 24, 29))
    ImageDraw.Draw(imagen).text((8, 4), nombre, font=fuente, fill=(245, 245, 245), anchor='lt')
    return np.asarray(imagen)[:, :, ::-1]


def resaltar_jugador(frame, jugador, nombre=None):
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    imagen = cv2.cvtColor(gris, cv2.COLOR_GRAY2BGR)
    if jugador is None:
        cv2.putText(imagen, 'Buscando al jugador seleccionado', (18, max(24, frame.shape[0] - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(imagen, 'Buscando al jugador seleccionado', (18, max(24, frame.shape[0] - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 1, cv2.LINE_AA)
        return imagen
    if jugador is not None:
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
            etiqueta = nombre or 'Jugador seleccionado'
            placa = rotulo(f'{etiqueta} · Última posición' if temporal else etiqueta)
            h, w = min(alto, placa.shape[0]), min(ancho, placa.shape[1])
            x, y = min(x1, ancho - w), max(0, y1 - h - 3)
            imagen[y:y+h, x:x+w] = placa[:h, :w]
    return imagen


def agregar_mapa(imagen, lienzo):
    alto, ancho = imagen.shape[:2]
    ancho_mapa = min(round(ancho * .25), 480)
    alto_mapa = max(1, round(ancho_mapa * lienzo.shape[0] / lienzo.shape[1]))
    margen = min(12, alto // 30, ancho // 30)
    if ancho_mapa and alto_mapa + margen <= alto:
        imagen[margen:margen + alto_mapa, margen:margen + ancho_mapa] = cv2.resize(
            lienzo, (ancho_mapa, alto_mapa), interpolation=cv2.INTER_AREA)
