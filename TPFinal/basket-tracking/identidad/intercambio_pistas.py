"""Detecta cuándo el ID local queda sobre otra persona tras un cruce."""

from collections import deque

from identidad.apariencia_individual import VistaApariencia, comparar
from identidad.seguimiento_jugadores import SeguimientoJugadores


class IntercambioPistas:
    def __init__(self, fps):
        self.fps = fps
        self.contactos = {}
        self.ultima_vista = {}
        self.reaparecidas = set()
        self.discrepancias = deque(maxlen=3)
        self.hasta = -1

    def revisar(self, seguimiento, detecciones, frame):
        """Sólo reconsiderar IDs que estuvieron en contacto con el seleccionado."""
        raw = seguimiento.ultimo_raw
        original = next((d for d in detecciones if d['raw_id'] == raw), None)
        self.contactos = {i: f for i, f in self.contactos.items()
                          if frame - f <= .85 * self.fps}
        if not seguimiento.movimiento or frame - seguimiento.ultimo_frame > seguimiento.limite_cruce:
            return set()
        if original is not None:
            for d in detecciones:
                if (d['raw_id'] >= 0 and d['raw_id'] != raw and d['confianza'] >= .12
                        and SeguimientoJugadores.iou(original['box'], d['box']) >= .12):
                    self.contactos[d['raw_id']] = frame
            if seguimiento.limpia(original):
                self._verificar_original(seguimiento, original, frame)
        # Dos cajas se funden durante el cruce y sólo reaparece el ID que
        # antes pertenecía a la otra persona. Recordar el hueco, incluso si
        # los primeros recortes tras la separación todavía están mezclados.
        self.reaparecidas.intersection_update(self.contactos)
        visibles = {d['raw_id'] for d in detecciones}
        for otro in self.contactos.keys() & visibles:
            if frame - self.ultima_vista.get(otro, frame) >= 3:
                self.reaparecidas.add(otro)
            self.ultima_vista[otro] = frame
        self.ultima_vista = {i: f for i, f in self.ultima_vista.items() if i in self.contactos}
        desaparecida = (original is None and seguimiento.cruce_reciente
                        and not (seguimiento.salida_probable or seguimiento.hacia_fuera)
                        and 2 <= frame - seguimiento.ultimo_frame <= max(4, round(.7 * self.fps)))
        contradiccion = frame <= self.hasta or seguimiento.torso.bloqueado == raw
        if not (contradiccion or desaparecida):
            return set()

        # El sustituto aún debe superar los filtros de equipo, dorsal y votos.
        alternativas = set()
        for d in detecciones:
            if (d['raw_id'] not in self.contactos or not seguimiento.limpia(d)
                    or not seguimiento.equipo_compatible(d) or not seguimiento.uniforme_confirmado(d)
                    or seguimiento.kalman.distancia(d['box']) > 1.15 or seguimiento.ancla is None):
                continue
            similitud = comparar(seguimiento.ancla, VistaApariencia.desde_deteccion(d, frame))
            if not contradiccion:
                if (d['raw_id'] not in self.reaparecidas or d['confianza'] < .45
                        or seguimiento.kalman.distancia(d['box']) > .95
                        or seguimiento.dorsal_contradictorio(d)):
                    continue
                # La vista de espalda puede diferir del perfil elegido al inicio.
                # Admitirla si OSNet la respalda o hay varias regiones visibles.
                if similitud.reid is None:
                    if similitud.apariencia < .76 or similitud.regiones < 2:
                        continue
                elif similitud.apariencia < .60 or similitud.reid < .60:
                    continue
                d['tras_fusion'] = True
            elif similitud.apariencia < .68 or (similitud.reid is not None and similitud.reid < .58):
                continue
            alternativas.add(d['raw_id'])
        return alternativas

    def _verificar_original(self, seguimiento, d, frame):
        if d.get('arbitro'):
            self.hasta = frame + round(.4 * self.fps)
            return
        if seguimiento.ancla is None or not (self.contactos or seguimiento.cruce_reciente
                                              or seguimiento.estabilizando):
            return
        # Una vista distinta del clic no evidencia un intercambio si la
        # camiseta y la trayectoria del blanco siguen siendo inequívocas.
        if (seguimiento.usar_pesos_blanco() and frame == seguimiento.ultimo_frame + 1
                and d.get('veredicto_torso') == 'compatible'
                and not seguimiento.dorsal_contradictorio(d)
                and seguimiento.equipo_compatible(d)
                and seguimiento.kalman.distancia(d['box']) <= .20
                and SeguimientoJugadores.iou(seguimiento.movimiento[-1][1], d['box']) >= .60):
            self.discrepancias.clear()
            self.hasta = -1
            return
        sim = comparar(seguimiento.ancla, VistaApariencia.desde_deteccion(d, frame))
        if sim.apariencia >= .70 and (sim.reid is None or sim.reid >= .62):
            self.discrepancias.clear()
            self.hasta = -1
            return
        # No repetir un embedding de caché. Sin OSNet exigir tres vistas débiles.
        profunda = sim.reid is not None
        if sim.apariencia < (.60 if profunda else .50) and (not profunda or sim.reid < .55):
            self.discrepancias.append((frame, profunda))
        recientes = [red for f, red in self.discrepancias if frame - f <= max(3, .25 * self.fps)]
        if sum(recientes) >= 2 or len(recientes) >= 3:
            self.hasta = frame + round(.4 * self.fps)
