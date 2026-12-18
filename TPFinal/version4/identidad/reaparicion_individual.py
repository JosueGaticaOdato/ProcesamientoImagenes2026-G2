"""Valida las reapariciones del jugador elegido antes de asignar su ID lógico."""

from dataclasses import dataclass

import numpy as np

SOLAPE_LIMPIO = .12
SOLAPE_CONTINUIDAD = .18
IOU_CONTINUIDAD_PARCIAL = .65
VISTAS_REAPARICION = 3
SIMILITUD_MINIMA = .86
MARGEN_IDENTIDAD = .05
SIMILITUD_MINIMA_BP = .80
MARGEN_BP = .08
MARGEN_BP_CON_OSNET = .05


@dataclass
class CandidatoReaparicion:
    raw_id: int
    frame: int
    caja: np.ndarray
    vistas: int
    por_partes: bool = False


class ReaparicionIndividual:
    """Conserva la racha de evidencia sin actualizar la galería del jugador."""

    def __init__(self):
        self.reiniciar()

    def reiniciar(self):
        self.candidato = None
        self.raw_autorizado = None
        self.raw_autorizado_partes = None
        self.continuidad_aislada = False
        self.continuidad_parcial = False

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

    def continuar_solape(self, seguimiento, objetivo, detecciones, frame, equipo, dorsal):
        """Conserva por pocos cuadros una caja ya confirmada si sigue siendo inequívoca."""
        anterior = objetivo['historia'][-1]
        if (not objetivo.get('espacio_valido', True) or frame != anterior['frame'] + 1
                or anterior['raw_id'] < 0):
            return None
        limpia = next((m['frame'] for m in reversed(objetivo['historia'])
                       if not m.get('ocluido') and m.get('solape', 0.) <= SOLAPE_LIMPIO), None)
        if limpia is None or frame - limpia > max(3, seguimiento.memoria // 12):
            return None
        for d in detecciones:
            solape = d.get('solape', 0.)
            if (d['raw_id'] != anterior['raw_id'] or not seguimiento.raw_coincide(objetivo, d['raw_id'], frame)
                    or d['confianza'] < .50 or d.get('ocluido') or solape > SOLAPE_CONTINUIDAD
                    or (solape <= SOLAPE_LIMPIO and not anterior.get('continuidad_parcial'))):
                continue
            if not candidato_apto(d, equipo, dorsal, solape_maximo=SOLAPE_CONTINUIDAD):
                continue
            propia = seguimiento.iou(anterior['box'], d['box'])
            rival = max((seguimiento.iou(anterior['box'], r['box']) for r in detecciones if r is not d), default=0.)
            if propia >= IOU_CONTINUIDAD_PARCIAL and propia - rival >= .30:
                return d
        return None

    def evaluar(self, seguimiento, objetivo, detecciones, frame):
        self.raw_autorizado = None
        self.raw_autorizado_partes = None
        self.continuidad_aislada = False
        self.continuidad_parcial = False
        if objetivo is None:
            self.reiniciar()
            return

        equipo = objetivo['equipo']
        dorsal = seguimiento.dorsal_confirmado(objetivo)
        aptas = [d for d in detecciones if candidato_apto(d, equipo, dorsal)]
        if dorsal is not None and equipo in (0, 1):
            coinciden = [d for d in aptas if d.get('dorsal_verificado') and d.get('dorsal') == dorsal
                         and d['equipo'] == equipo]
            if coinciden:
                self.reiniciar()
                if len(coinciden) == 1:
                    self.raw_autorizado = coinciden[0]['raw_id']
                return

        parcial = self.continuar_solape(seguimiento, objetivo, detecciones, frame, equipo, dorsal)
        if parcial is not None:
            self.reiniciar()
            self.raw_autorizado = parcial['raw_id']
            self.continuidad_parcial = parcial.get('solape', 0.) > SOLAPE_LIMPIO
            return

        rivales = [t for t in seguimiento.tracks if t is not objetivo and t['id'] is not None
                   and (equipo is None or t['equipo'] in (None, equipo))]
        puntuadas = []
        anterior = objetivo['historia'][-1]
        for d in aptas:
            propia = (seguimiento.similitud_reid(objetivo, d, incluir_galeria=True)
                      if d.get('reid_frame') == frame and not d.get('apariencia_dudosa') else None)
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

        osnet = mejor_candidato(puntuadas, SIMILITUD_MINIMA, MARGEN_IDENTIDAD)
        puntuadas_bp = [(d['similitud_bpbreid'], d) for d in detecciones
                         if d.get('similitud_bpbreid') is not None and not d.get('apariencia_dudosa')
                         and candidato_apto(d, equipo, dorsal, solape_maximo=SOLAPE_CONTINUIDAD)]
        por_partes = mejor_candidato(puntuadas_bp, SIMILITUD_MINIMA_BP, MARGEN_BP)
        if por_partes is None and osnet is not None:
            corroborado = mejor_candidato(puntuadas_bp, SIMILITUD_MINIMA_BP, MARGEN_BP_CON_OSNET)
            if corroborado is osnet:
                por_partes = corroborado
        if por_partes is not None and (osnet is None or osnet['raw_id'] == por_partes['raw_id']):
            self.registrar(por_partes, frame, seguimiento.iou, por_partes=True)
        elif osnet is not None and por_partes is None:
            self.registrar(osnet, frame, seguimiento.iou)
        else:
            self.reiniciar()

    def registrar(self, deteccion, frame, iou, *, por_partes=False):
        raw, caja = deteccion['raw_id'], deteccion['box']
        anterior = self.candidato
        consecutiva = (anterior is not None and anterior.raw_id == raw and anterior.frame + 1 == frame
                       and anterior.por_partes == por_partes
                       and iou(anterior.caja, caja) >= .35)
        vistas = anterior.vistas + 1 if consecutiva else 1
        self.candidato = CandidatoReaparicion(raw, frame, caja.copy(), vistas, por_partes)
        if vistas >= VISTAS_REAPARICION:
            self.raw_autorizado = raw
            if por_partes:
                self.raw_autorizado_partes = raw
                self.continuidad_parcial = deteccion.get('solape', 0.) > SOLAPE_LIMPIO


def mejor_candidato(puntuadas, minimo, margen):
    puntuadas.sort(key=lambda par: par[0], reverse=True)
    if not puntuadas or puntuadas[0][0] < minimo:
        return None
    if len(puntuadas) > 1 and puntuadas[0][0] - puntuadas[1][0] < margen:
        return None
    return puntuadas[0][1]


def candidato_apto(deteccion, equipo, dorsal, *, solape_maximo=SOLAPE_LIMPIO):
    return (deteccion['raw_id'] >= 0 and deteccion['confianza'] >= .25
            and not deteccion.get('ocluido') and deteccion.get('solape', 0.) <= solape_maximo
            and not deteccion.get('uniforme_contradictorio')
            and (equipo is None or not deteccion.get('equipo_fuerte') or deteccion['equipo'] == equipo)
            and (dorsal is None or not deteccion.get('dorsal_verificado') or deteccion.get('dorsal') == dorsal))
