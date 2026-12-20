"""Compañeros vistos por separado antes de un cruce del jugador elegido."""

from collections import deque
from dataclasses import dataclass, field
from math import hypot


def _posicion(d):
    x1, y1, x2, y2 = d['box']
    return (x1 + x2) / 2, (y1 + y2) / 2, max(1., y2 - y1)


def _fiable(d, equipo):
    return (d['equipo'] == equipo and d['confianza'] >= .35
            and not d.get('ocluido') and d['solape'] <= .12 and d.get('contencion', 0.) <= .30
            and not d.get('arbitro') and not d.get('uniforme_contradictorio')
            and d.get('veredicto_torso') != 'rival'
            and (d.get('equipo_fuerte') or d.get('veredicto_torso') == 'compatible'))


@dataclass
class _Pista:
    ultima: int
    posicion: tuple
    coincidencias: deque = field(default_factory=lambda: deque(maxlen=2))


class Coexistencia:
    def __init__(self, fps):
        self.fps = fps
        self.ausencia = max(1, round(.4 * fps))
        self.vigencia = round(3 * fps)
        self.pistas = {}

    def actualizar(self, detecciones, frame):
        """Una caja mezclada mantiene la continuidad, sin renovar la evidencia."""
        visibles = {d['raw_id']: d for d in detecciones}
        for raw, pista in list(self.pistas.items()):
            demora = frame - pista.ultima
            if demora > self.ausencia or frame - pista.coincidencias[-1] > self.vigencia:
                del self.pistas[raw]
            elif raw in visibles:
                x, y, alto = pista.posicion
                nx, ny, nuevo_alto = _posicion(visibles[raw])
                limite = max(alto, nuevo_alto) * (.65 + 2 * demora / self.fps)
                if hypot(nx - x, ny - y) > limite:
                    del self.pistas[raw]
                    continue
                pista.ultima = frame
                pista.posicion = nx, ny, nuevo_alto

    def registrar(self, elegida, detecciones, frame):
        raw = elegida['raw_id']
        self.pistas.pop(raw, None)
        equipo = elegida['equipo']
        # La salida del seguimiento puede llevar el equipo fijado por el clic.
        original = next((d for d in detecciones if d['raw_id'] == raw), elegida)
        if raw < 0 or equipo not in (0, 1) or not _fiable(original, equipo):
            return
        x1, y1, x2, y2 = original['box']
        for d in detecciones:
            otro = d['raw_id']
            if otro < 0 or otro == raw or not _fiable(d, equipo):
                continue
            a, b, c, e = d['box']
            if x1 < c and a < x2 and y1 < e and b < y2:
                continue
            pista = self.pistas.setdefault(otro, _Pista(frame, _posicion(d)))
            if not pista.coincidencias or pista.coincidencias[-1] != frame:
                pista.coincidencias.append(frame)

    def conocida(self, raw, frame):
        pista = self.pistas.get(raw)
        return (pista is not None and frame - pista.ultima <= self.ausencia
                and len(pista.coincidencias) == 2
                and frame - pista.coincidencias[0] <= self.vigencia)
