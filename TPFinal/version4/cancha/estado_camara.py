"""Estima cámara y piso, y conserva el contorno estable entre cuadros."""

from dataclasses import dataclass

import numpy as np

from cancha.deteccion_piso import obtener_contorno_cancha
from cancha.movimiento import MovimientoCamara


@dataclass
class Plano:
    matriz: np.ndarray | None
    cancha: np.ndarray | None
    cercano: bool
    corte: bool
    cambio: bool


class EstadoCamara:
    def __init__(self):
        self.movimiento = MovimientoCamara(detectar_cortes=True)
        self.estable = None
        self.cercano_anterior = False

    def estimar(self, frame):
        """Calcula el movimiento y el contorno candidato antes de correr YOLO."""
        matriz = self.movimiento.actualizar(frame)
        return matriz, self.movimiento.corte, obtener_contorno_cancha(frame)

    def resolver(self, frame, cajas, estimacion):
        """Usa el tamaño de las personas para reconocer primeros planos."""
        matriz, corte, contorno = estimacion
        alto, ancho = frame.shape[:2]
        lados = cajas[:, 2:] - cajas[:, :2]
        cercano = bool(np.any((np.prod(lados, axis=1) > ancho * alto * .18)
                              & (lados[:, 1] > alto * .65)))
        cambio = cercano != self.cercano_anterior
        self.cercano_anterior = cercano
        if cambio or corte:
            self.estable = None
            matriz = None
        if cercano or contorno is None:
            return Plano(matriz, None, cercano, corte, cambio)

        propuesta = contorno.reshape(4, 2).astype(np.float32)
        if self.estable is None:
            self.estable = propuesta
        else:
            salto = float(np.mean(np.linalg.norm(propuesta - self.estable, axis=1)))
            if salto < ancho * .08:
                self.estable = .82 * self.estable + .18 * propuesta
        return Plano(matriz, self.estable.reshape(-1, 1, 2), cercano, corte, cambio)
