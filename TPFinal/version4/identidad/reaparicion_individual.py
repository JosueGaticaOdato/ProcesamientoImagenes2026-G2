"""Valida las reapariciones del jugador elegido antes de asignar su ID lógico."""

from dataclasses import dataclass

import numpy as np

from identidad.traza_reaparicion import TrazaReaparicion

SOLAPE_LIMPIO = .12
SOLAPE_CONTINUIDAD = .18
IOU_CONTINUIDAD_PARCIAL = .65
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

    def __init__(self, diagnostico=False):
        self.diagnostico = diagnostico
        self.traza = None
        self.candidato = None
        self.raw_autorizado = None
        self.continuidad_aislada = False
        self.continuidad_parcial = False

    def reiniciar(self):
        self.candidato = None
        self.raw_autorizado = None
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
        """Conserva por pocos cuadros una caja ya confirmada si sigue siendo inequ?voca."""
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
            if filtrar_candidato(d, equipo, dorsal, solape_maximo=SOLAPE_CONTINUIDAD) is not None:
                continue
            propia = seguimiento.iou(anterior['box'], d['box'])
            rival = max((seguimiento.iou(anterior['box'], r['box']) for r in detecciones if r is not d), default=0.)
            self.anotar(d['raw_id'], iou_previo=propia, iou_rival=rival)
            if propia >= IOU_CONTINUIDAD_PARCIAL and propia - rival >= .30:
                return d
            self.anotar(d['raw_id'], asociacion='continuidad_ambigua')
        return None

    def anotar(self, raw, **datos):
        if self.traza is not None:
            self.traza.candidato(raw, **datos)

    def fase(self, fase):
        if self.traza is not None:
            self.traza.fase = fase

    def evaluar(self, seguimiento, objetivo, detecciones, frame):
        if self.diagnostico:
            self.traza = TrazaReaparicion(objetivo, detecciones, frame)
        self.raw_autorizado = None
        self.continuidad_aislada = False
        self.continuidad_parcial = False
        if objetivo is None:
            self.reiniciar()
            return

        equipo = objetivo['equipo']
        dorsal = seguimiento.dorsal_confirmado(objetivo)
        aptas = []
        for d in detecciones:
            motivo = filtrar_candidato(d, equipo, dorsal)
            if motivo is None:
                aptas.append(d)
            else:
                self.anotar(d['raw_id'], motivo=motivo)
        self.fase('evaluando' if aptas else 'sin_candidatos')
        if dorsal is not None and equipo in (0, 1):
            coinciden = [d for d in aptas if d.get('dorsal_verificado') and d.get('dorsal') == dorsal
                         and d['equipo'] == equipo]
            if coinciden:
                self.reiniciar()
                if len(coinciden) == 1:
                    self.raw_autorizado = coinciden[0]['raw_id']
                    self.anotar(self.raw_autorizado, motivo='por_dorsal')
                    self.fase('autorizado')
                else:
                    for d in coinciden:
                        self.anotar(d['raw_id'], motivo='dorsal_duplicado')
                    self.fase('ambiguo')
                return

        parcial = self.continuar_solape(seguimiento, objetivo, detecciones, frame, equipo, dorsal)
        if parcial is not None:
            self.reiniciar()
            self.raw_autorizado = parcial['raw_id']
            self.continuidad_parcial = parcial.get('solape', 0.) > SOLAPE_LIMPIO
            self.anotar(self.raw_autorizado, motivo='continuidad_parcial' if self.continuidad_parcial else 'continuidad')
            self.fase('autorizado')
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
            self.anotar(d['raw_id'], similitud=propia, rival=rival if rival >= 0 else None)
            aislada = (d.get('solape', 0.) <= .06 and anterior.get('solape', 0.) <= .06
                       and seguimiento.iou(anterior['box'], d['box']) >= .65)
            minimo, margen = (.58, .18) if aislada else (.75, .05)
            if (self.continua(objetivo, d['raw_id'], d['box'], d.get('solape', 0.), frame, seguimiento.iou)
                    and seguimiento.raw_coincide(objetivo, d['raw_id'], frame)
                    and (propia is None or (propia >= minimo and rival - propia < margen))):
                self.reiniciar()
                self.raw_autorizado = d['raw_id']
                self.continuidad_aislada = aislada
                self.anotar(d['raw_id'], motivo='continuidad')
                self.fase('autorizado')
                return
            if propia is None:
                motivo = 'sin_vector' if d.get('reid') is None else (
                    'vector_anterior' if d.get('reid_frame') != frame else 'sin_referencia')
            elif propia - rival < MARGEN_IDENTIDAD:
                motivo = 'similar_a_rival'
            else:
                puntuadas.append((propia, d))
                motivo = 'similitud_baja' if propia < SIMILITUD_MINIMA else 'candidato'
            self.anotar(d['raw_id'], motivo=motivo)

        puntuadas.sort(key=lambda par: par[0], reverse=True)
        if not puntuadas or puntuadas[0][0] < SIMILITUD_MINIMA:
            self.reiniciar()
            self.fase('sin_coincidencia' if aptas else 'sin_candidatos')
            return
        if len(puntuadas) > 1 and puntuadas[0][0] - puntuadas[1][0] < MARGEN_IDENTIDAD:
            self.reiniciar()
            self.fase('ambiguo')
            for _, d in puntuadas[:2]:
                self.anotar(d['raw_id'], motivo='empate')
            return
        self.registrar(puntuadas[0][1], frame, seguimiento.iou)

    def registrar(self, deteccion, frame, iou):
        raw, caja = deteccion['raw_id'], deteccion['box']
        anterior = self.candidato
        consecutiva = (anterior is not None and anterior.raw_id == raw and anterior.frame + 1 == frame
                       and iou(anterior.caja, caja) >= .35)
        vistas = anterior.vistas + 1 if consecutiva else 1
        self.candidato = CandidatoReaparicion(raw, frame, caja.copy(), vistas)
        confirmada = vistas >= VISTAS_REAPARICION
        if confirmada:
            self.raw_autorizado = raw
        self.anotar(raw, motivo='reaparicion' if confirmada else 'en_racha', vistas=vistas)
        self.fase('autorizado' if confirmada else 'en_racha')


def filtrar_candidato(deteccion, equipo, dorsal, *, solape_maximo=SOLAPE_LIMPIO):
    """Explica un descarte inicial usando los mismos umbrales de seguimiento."""
    if deteccion['raw_id'] < 0:
        return 'sin_pista'
    if deteccion['confianza'] < .25:
        return 'confianza_baja'
    if deteccion.get('ocluido') or deteccion.get('solape', 0.) > solape_maximo:
        return 'solape'
    if (deteccion.get('uniforme_contradictorio') or
            (equipo is not None and deteccion.get('equipo_fuerte') and deteccion['equipo'] != equipo)):
        return 'equipo_distinto'
    if dorsal is not None and deteccion.get('dorsal_verificado') and deteccion.get('dorsal') != dorsal:
        return 'dorsal_distinto'
    return None
