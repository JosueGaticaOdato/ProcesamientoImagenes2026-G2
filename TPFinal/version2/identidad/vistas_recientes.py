"""Referencias OSNet de un tramo continuo de la pista individual."""

from collections import deque
from copy import copy
from itertools import combinations

from identidad.apariencia_individual import Comparacion, VistaApariencia, comparar


class VistasRecientes:
    def __init__(self, fps):
        self.fps = fps
        self.vistas = deque(maxlen=6)
        self.limpiar()

    def limpiar(self):
        self.vistas.clear()
        self.raw = None
        self.ultimo = None

    def copia(self):
        """Congela el historial sin duplicar los vectores de sólo lectura."""
        resultado = copy(self)
        resultado.vistas = self.vistas.copy()
        return resultado

    @staticmethod
    def respalda(reciente, apariencia, reid):
        """El giro exige evidencia independiente de la camiseta y del clic."""
        return (apariencia >= .42 and reid >= .45 and reciente.reid >= .84
                and reciente.apariencia >= .64 and reciente.regiones >= 1
                and (reciente.detalle_inferior is None or reciente.detalle_inferior >= .55))

    def _depurar(self, frame):
        while self.vistas and frame - self.vistas[0][0] > 2.7 * self.fps:
            self.vistas.popleft()

    def registrar(self, vista: VistaApariencia, frame, raw):
        if raw != self.raw or (self.ultimo is not None and frame - self.ultimo > .65 * self.fps):
            self.limpiar()
        if vista.reid is None:
            return
        self.raw = raw
        self.ultimo = frame
        self._depurar(frame)
        if not self.vistas or frame - self.vistas[-1][0] >= .12 * self.fps:
            self.vistas.append((frame, vista))

    def comparar(self, actual: VistaApariencia, frame) -> Comparacion | None:
        """Elige el par de mayor puntaje medio que concuerda entre sí."""
        self._depurar(frame)
        if actual.reid is None or len(self.vistas) < 2:
            return None
        muestras = [(v, comparar(v, actual)) for i, v in self.vistas if i < frame]
        pares = ((a, b) for (v, a), (w, b) in combinations(muestras, 2)
                 if float(v.reid @ w.reid) >= .78)
        mejor = max(pares, key=lambda par: par[0].puntaje + par[1].puntaje, default=None)
        if mejor is None:
            return None
        a, b = mejor
        detalles = [c.detalle_inferior for c in mejor if c.detalle_inferior is not None]
        return Comparacion(
            (a.apariencia + b.apariencia) / 2,
            (a.reid + b.reid) / 2,
            (a.regiones + b.regiones) // 2,
            sum(detalles) / len(detalles) if detalles else None,
            (a.partes_pose + b.partes_pose) // 2,
        )
