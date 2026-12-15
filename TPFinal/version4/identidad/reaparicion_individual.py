"""Valida las reapariciones del jugador elegido antes de asignar su ID lógico."""

from dataclasses import dataclass

import numpy as np


SOLAPE_LIMPIO = .12
VISTAS_REAPARICION = 3
SIMILITUD_MINIMA = .86
MARGEN_IDENTIDAD = .05


@dataclass
class CandidatoReaparicion:
    raw_id: int
    frame: int
    caja: np.ndarray
    vistas: int


class ReaparicionIndividual:
    """Conserva la racha de evidencia sin actualizar la galería del jugador."""

    def __init__(self):
        self.candidato = None
        self.raw_autorizado = None
        self.continuidad_aislada = False

    def reiniciar(self):
        self.candidato = None
        self.raw_autorizado = None
        self.continuidad_aislada = False

    @staticmethod
    def continua(track, raw, caja, solape, frame, iou):
        anterior = track['historia'][-1]
        if (not track.get('espacio_valido', True) or raw < 0 or raw != anterior['raw_id']
                or frame != anterior['frame'] + 1 or solape > SOLAPE_LIMPIO
                or anterior.get('ocluido') or anterior.get('solape', 0.) > SOLAPE_LIMPIO):
            return False
        lado_previo = anterior['box'][2:] - anterior['box'][:2]
        lado_actual = caja[2:] - caja[:2]
        proporcion = np.prod(lado_actual) / max(1., np.prod(lado_previo))
        return .65 <= proporcion <= 1.50 and iou(anterior['box'], caja) >= .40

    def evaluar(self, seguimiento, objetivo, detecciones, frame):
        self.raw_autorizado = None
        self.continuidad_aislada = False
        if objetivo is None:
            self.reiniciar()
            return

        equipo = objetivo['equipo']
        dorsal = seguimiento.dorsal_confirmado(objetivo)
        aptas = [d for d in detecciones if d['raw_id'] >= 0 and d['confianza'] >= .25
                 and not d.get('ocluido') and d.get('solape', 0.) <= SOLAPE_LIMPIO
                 and not d.get('uniforme_contradictorio')
                 and (equipo is None or not d.get('equipo_fuerte') or d['equipo'] == equipo)
                 and (dorsal is None or not d.get('dorsal_verificado') or d.get('dorsal') == dorsal)]
        if dorsal is not None and equipo in (0, 1):
            coinciden = [d for d in aptas if d.get('dorsal_verificado') and d.get('dorsal') == dorsal
                         and d['equipo'] == equipo]
            if coinciden:
                self.reiniciar()
                if len(coinciden) == 1:
                    self.raw_autorizado = coinciden[0]['raw_id']
                return

        rivales = [t for t in seguimiento.tracks if t is not objetivo and t['id'] is not None
                   and (equipo is None or t['equipo'] in (None, equipo))]
        puntuadas = []
        anterior = objetivo['historia'][-1]
        for d in aptas:
            propia = (seguimiento.similitud_reid(objetivo, d, incluir_galeria=True)
                      if d.get('reid_frame') == frame else None)
            comparaciones = [seguimiento.similitud_reid(t, d) for t in rivales] if propia is not None else ()
            rival = max((p for p in comparaciones if p is not None), default=-1.)
            aislada = (d.get('solape', 0.) <= .06 and anterior.get('solape', 0.) <= .06
                       and seguimiento.iou(anterior['box'], d['box']) >= .65)
            minimo, margen = (.58, .18) if aislada else (.75, .05)
            if (self.continua(objetivo, d['raw_id'], d['box'], d.get('solape', 0.), frame, seguimiento.iou)
                    and seguimiento.raw_coincide(objetivo, d['raw_id'], frame)
                    and (propia is None or (propia >= minimo and rival - propia < margen))):
                self.reiniciar()
                self.raw_autorizado = d['raw_id']
                self.continuidad_aislada = aislada
                return
            if propia is not None and propia - rival >= MARGEN_IDENTIDAD:
                puntuadas.append((propia, d))

        puntuadas.sort(key=lambda par: par[0], reverse=True)
        if (not puntuadas or puntuadas[0][0] < SIMILITUD_MINIMA
                or (len(puntuadas) > 1 and puntuadas[0][0] - puntuadas[1][0] < MARGEN_IDENTIDAD)):
            self.reiniciar()
            return
        self.registrar(puntuadas[0][1], frame, seguimiento.iou)

    def registrar(self, deteccion, frame, iou):
        raw, caja = deteccion['raw_id'], deteccion['box']
        anterior = self.candidato
        consecutiva = (anterior is not None and anterior.raw_id == raw and anterior.frame + 1 == frame
                       and iou(anterior.caja, caja) >= .35)
        vistas = anterior.vistas + 1 if consecutiva else 1
        self.candidato = CandidatoReaparicion(raw, frame, caja.copy(), vistas)
        if vistas >= VISTAS_REAPARICION:
            self.raw_autorizado = raw
