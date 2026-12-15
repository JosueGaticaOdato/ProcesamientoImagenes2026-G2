"""Lectura y posicionamiento de un tramo de video con OpenCV."""

from contextlib import contextmanager
from dataclasses import dataclass
from math import isfinite
import sys

import cv2


@dataclass(frozen=True)
class Tramo:
    fps: float
    ancho: int
    alto: int
    primero: int
    total_video: int
    limite: int | None

    @property
    def total_objetivo(self):
        """Cantidad prevista de cuadros, o cero si el archivo no la informa."""
        disponibles = max(0, self.total_video - self.primero)
        if self.limite is None:
            return disponibles
        return min(disponibles, self.limite) if self.total_video > 0 else self.limite

    def segundo(self, indice):
        """Tiempo de un cuadro relativo al comienzo del tramo."""
        return (self.primero + indice) / self.fps

    def cuadros(self, captura):
        """Entrega cuadros numerados desde cero hasta el límite o fin de lectura."""
        indice = 0
        while self.limite is None or indice < self.limite:
            ok, frame = captura.read()
            if not ok:
                break
            yield indice, frame
            indice += 1


def abrir_video(ruta):
    captura = cv2.VideoCapture(str(ruta))
    if not captura.isOpened():
        captura.release()
        raise ValueError('No se pudo abrir el video.')
    return captura


def datos_video(captura):
    fps = captura.get(cv2.CAP_PROP_FPS)
    total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
    if not isfinite(fps) or fps <= 0:
        raise ValueError('El archivo no tiene una frecuencia de cuadros válida.')
    return fps, total


def validar_inicio(segundo, fps, total):
    if not isfinite(segundo) or not 0 <= segundo < (total / fps if total > 0 else sys.maxsize / fps):
        raise ValueError('El segundo inicial está fuera del video.')
    return int(segundo * fps)


def posicionar(captura, cuadro):
    if not captura.set(cv2.CAP_PROP_POS_FRAMES, cuadro):
        raise ValueError('No se pudo posicionar la lectura en el cuadro solicitado.')


@contextmanager
def abrir_tramo(video, inicio, duracion):
    captura = abrir_video(video)
    try:
        fps, total = datos_video(captura)
        cuadro = validar_inicio(inicio, fps, total)
        ancho = int(captura.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(captura.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if ancho <= 0 or alto <= 0:
            raise ValueError('El archivo no tiene dimensiones de video válidas.')
        limite = max(1, int(duracion * fps)) if duracion else None
        posicionar(captura, cuadro)
        yield captura, Tramo(fps, ancho, alto, cuadro, total, limite)
    finally:
        captura.release()
