"""Verificación independiente de camiseta para proteger la identidad en cruces."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PerfilTorso:
    lab: np.ndarray
    histograma: np.ndarray
    claros: float
    oscuros: float
    fuente: str


def perfil_torso(bgr, fuente):
    """Mide sólo píxeles de torso. Acepta una imagen o una lista de píxeles BGR."""
    if bgr is None or bgr.size < 3 * 80:
        return None
    pixeles = np.ascontiguousarray(bgr.reshape(-1, 1, 3))
    lab = np.median(cv2.cvtColor(pixeles, cv2.COLOR_BGR2LAB)[:, 0], axis=0)
    hsv = cv2.cvtColor(pixeles, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, 0].T
    # En telas poco saturadas el tono es inestable. Reservar una categoría neutra.
    tono = np.where(s < 50, 12, h.astype(np.int32) * 12 // 180)
    indice = (tono * 4 + s // 64) * 6 + v.astype(np.int32) * 6 // 256
    histograma = np.sqrt(np.bincount(indice, minlength=13 * 4 * 6) / len(v))
    return PerfilTorso(lab, histograma, float(np.mean((s < 85) & (v >= 145))),
                       float(np.mean(v < 95)), fuente)


def uniforme_arbitral(cuerpo):
    """Busca el patrón gris con pantalón negro largo del árbitro de este partido."""
    if cuerpo is None:
        return False
    alto, ancho = cuerpo.shape[:2]
    if alto < 64 or ancho < 20:
        return False
    centro = cuerpo[:, int(.23 * ancho):int(.77 * ancho)]
    _, s, v = cv2.split(cv2.cvtColor(centro, cv2.COLOR_BGR2HSV))
    torso = slice(int(.20 * alto), int(.43 * alto))
    gris = (s[torso] < 65) & (v[torso] >= 70) & (v[torso] <= 195)
    negro = (v < 82) & ((s < 90) | (v < 42))
    cintura = negro[int(.49 * alto):int(.66 * alto)]
    piernas = negro[int(.69 * alto):int(.87 * alto)]
    return bool(gris.mean() >= .48 and cintura.mean() >= .62 and piernas.mean() >= .38
                and np.median(v[torso]) - np.median(v[int(.49 * alto):int(.66 * alto)]) > 50)


def perfil_central(camiseta):
    """Respaldo conservador para cuadros sin articulaciones fiables. Entrada RGB."""
    h, w = camiseta.shape[:2]
    return perfil_torso(camiseta[h//6:5*h//6, w//4:3*w//4, ::-1], 'central')


class VerificadorTorso:
    """Mantiene una referencia fija y distingue rival, compatible y dudoso."""

    def __init__(self, centros, perfiles=None):
        self.centros = centros
        self.perfiles = perfiles or {}
        self.tolerado = None
        self.referencia = None
        self.rivales = {}
        self.bloqueado = None
        self.ultimo_conflicto = -1

    def limpiar_pistas(self):
        self.tolerado = None
        self.rivales.clear()
        self.bloqueado = None
        self.ultimo_conflicto = -1

    def evaluar(self, perfil, equipo):
        if perfil is None or self.referencia is None:
            return 'dudoso'
        inicial = self.referencia
        lab = float(np.linalg.norm(perfil.lab - inicial.lab))
        hsv = float(perfil.histograma @ inicial.histograma)
        contraste = abs((perfil.claros - perfil.oscuros) - (inicial.claros - inicial.oscuros))
        contrario = False
        if self.centros is not None and equipo in (0, 1):
            propio, rival = self.centros[equipo], self.centros[1 - equipo]
            modelo = self.perfiles.get(equipo)
            if modelo is not None and modelo.compatible(perfil.lab, rival):
                return 'compatible'
            distancia = np.linalg.norm(perfil.lab - rival)
            contrario = distancia < 48 and distancia + 22 < np.linalg.norm(perfil.lab - propio)
        # El recorte central puede incluir más parquet o brazos que la pose.
        limite = .65 if perfil.fuente == 'pose' else .90
        if lab > 40 and hsv < .55 and (contraste > limite or (contrario and contraste > .38)):
            return 'rival'
        if lab < 36 and (hsv >= .42 or contraste < .32) and not contrario:
            return 'compatible'
        return 'dudoso'

    def aislado(self, s, d, frame):
        """Sólo tolerar un cuadro de la misma trayectoria, nunca una reasignación."""
        if (self.bloqueado is not None or self.tolerado == (d['raw_id'], frame - 1)
                or frame != s.ultimo_frame + 1 or not s.movimiento or not s.limpia(d)
                or s.estado != 'visible' or s.confianza.valor < 80 or d['confianza'] < .45
                or s.equipo not in (0, 1) or d['equipo'] == 2
                or d.get('arbitro') or d.get('uniforme_contradictorio') or s.dorsal_contradictorio(d)):
            return False
        anterior = s.movimiento[-1][1]
        caja = d['box']
        inter = np.maximum(0., np.minimum(anterior[2:], caja[2:]) - np.maximum(anterior[:2], caja[:2]))
        union = np.prod(anterior[2:] - anterior[:2]) + np.prod(caja[2:] - caja[:2]) - np.prod(inter)
        return np.prod(inter) >= .60 * max(1., union) and s.kalman.distancia(caja) <= .18

    def revisar(self, seguimiento, detecciones, frame):
        """Una pista rival que toma el color del elegido puede haber intercambiado ID."""
        anterior = seguimiento.ultimo_raw
        equipo = seguimiento.equipo
        if frame - self.ultimo_conflicto > max(3, round(.5 * seguimiento.fps)):
            self.bloqueado = None
        self.rivales = {raw: i for raw, i in self.rivales.items()
                        if frame - i <= seguimiento.limite_cruce}
        for d in detecciones:
            raw = d['raw_id']
            perfil = d.get('perfil_torso')
            veredicto = self.evaluar(perfil, equipo)
            d['veredicto_torso'] = veredicto
            if raw == anterior:
                seguimiento.evidencia['torso_original'] = veredicto
                seguimiento.evidencia['fuente_torso'] = perfil.fuente if perfil is not None else None
                color_rival = (seguimiento.limpia(d) and d.get('equipo_fuerte')
                               and equipo in (0, 1) and d['equipo'] == 1 - equipo)
                bloqueo = veredicto == 'rival' or (color_rival and veredicto != 'compatible')
                # Una señal aislada puede variar en un cruce. Dos señales
                # simultáneas de otro equipo conservan el bloqueo inmediato.
                evidencias_rivales = color_rival and veredicto == 'rival'
                if bloqueo and not evidencias_rivales and self.aislado(seguimiento, d, frame):
                    self.tolerado = (raw, frame)
                    d['torso_aislado'] = True
                    seguimiento.evidencia['torso_aislado'] = True
                    continue
                if bloqueo:
                    self.bloqueado = raw
                    self.ultimo_conflicto = frame
                elif veredicto == 'compatible' and seguimiento.limpia(d):
                    self.bloqueado = None
            elif raw >= 0 and d.get('equipo_fuerte') and equipo in (0, 1) and d['equipo'] == 1 - equipo:
                self.rivales[raw] = frame

        if (self.bloqueado is None or not seguimiento.movimiento or seguimiento.salida_probable
                or frame - seguimiento.ultimo_frame > seguimiento.limite_cruce):
            return
        # Sólo liberar candidatos cercanos. Deben pasar los filtros de identidad,
        # movimiento, dorsal y votos, igual que cualquier otra pista nueva.
        for d in detecciones:
            raw = d['raw_id']
            if (raw in self.rivales and raw in seguimiento.otros and seguimiento.limpia(d)
                    and d['veredicto_torso'] == 'compatible' and d['equipo'] == equipo
                    and seguimiento.kalman.distancia(d['box']) <= .85):
                seguimiento.otros.pop(raw)
                seguimiento.evidencia.setdefault('liberadas', []).append(str(raw))
