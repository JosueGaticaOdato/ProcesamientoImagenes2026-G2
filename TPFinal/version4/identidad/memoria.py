"""Galerias de apariencia y recuperacion de una identidad reservada."""
import numpy as np

from deteccion.perfil_piernas import distancia_calzado, distancia_perfiles
from identidad.similitud_color import diferencia_paletas


DISTANCIA_PIERNA_CONTRADICTORIA = 23.


class MemoriaIdentidad:
    """Reglas internas de SeguimientoJugadores."""

    @staticmethod
    def similitud_reid(track, deteccion, *, incluir_galeria=False):
        actual = deteccion.get('reid')
        if actual is None:
            return None
        referencias = list(track.get('anclas', [])) + list(track.get('vistas_dorsal', []))
        if incluir_galeria:
            historia = list(track.get('galeria', ()))[-8:]
            referencias.extend(m['reid'] for m in historia if m.get('reid') is not None
                               and not m.get('ocluido') and m.get('solape', 0.) <= .12)
        if not referencias:
            historia = list(track.get('galeria', [])) or list(track['historia'])
            referencias = [m['reid'] for m in historia if m.get('reid') is not None]
        if not referencias:
            return None
        return float(max(v @ actual for v in referencias))

    @staticmethod
    def distancia_galeria(track, deteccion, clave, medir):
        """Contrasta la observacion con al menos tres vistas limpias recientes."""
        actual = deteccion.get(clave)
        if actual is None or deteccion.get('ocluido'):
            return None
        referencias = [m[clave] for m in track.get('galeria', ())
                       if m.get(clave) is not None and not m.get('ocluido')][-8:]
        distancias = [medir(ref, actual) for ref in referencias]
        comparables = sorted(d for d in distancias if d is not None)
        return float(np.mean(comparables[:3])) if len(comparables) >= 3 else None

    def penalizar_piernas(self, track, deteccion):
        distancia = self.distancia_galeria(track, deteccion, 'perfil_piernas', distancia_perfiles)
        if distancia is None:
            return 0.
        continuidad_aislada = self.reaparicion is not None and self.reaparicion.continuidad_aislada
        if (distancia >= DISTANCIA_PIERNA_CONTRADICTORIA and track['id'] == self.id_prioritario
                and not continuidad_aislada):
            if deteccion['raw_id'] >= 0:
                self.rechazos_piernas.add(deteccion['raw_id'])
            return 1000.
        return min(.18, max(0., distancia - 8.) * .008)

    def penalizar_calzado(self, track, deteccion):
        distancia = self.distancia_galeria(track, deteccion, 'color_zapatillas', distancia_calzado)
        # El calzado complementa la asociacion. El color puede variar al girar o pisar una sombra.
        return 0. if distancia is None else min(.10, max(0., distancia - 10.) * .004)

    def memoria_confiable(self, track, deteccion):
        if (deteccion.get('dorsal_verificado', False) and deteccion.get('dorsal') is not None
                and deteccion['dorsal'] == self.dorsal_confirmado(track)
                and deteccion.get('equipo') == track['equipo']):
            return True
        distancia = self.distancia_galeria(track, deteccion, 'perfil_piernas', distancia_perfiles)
        if distancia is not None and distancia >= DISTANCIA_PIERNA_CONTRADICTORIA:
            return False
        propio = self.similitud_reid(track, deteccion)
        if propio is None:
            return True
        rivales = [self.similitud_reid(t, deteccion) for t in self.tracks
                   if t is not track and t['id'] is not None and t['equipo'] == track['equipo']
                   and t.get('anclas')]
        rivales = [s for s in rivales if s is not None]
        return propio >= .75 and (not rivales or propio - max(rivales) >= .04)

    def fijar_ancla(self, track):
        if track.get('anclas'):
            return
        # La primera vista limpia queda fija: una asociacion posterior no la reemplaza.
        for muestra in track['galeria']:
            if muestra.get('reid') is not None and not muestra.get('ocluido', False):
                track['anclas'] = [muestra['reid'].copy()]
                return

    def costo_reidentificacion(self, reservado, candidato, equipo):
        """Comparar trayectoria nueva estable con galeria de identidad perdida."""
        if reservado['equipo'] != equipo:
            return 1000.0
        a = list(reservado.get('galeria', [])) or list(reservado['historia'])
        b = list(candidato['historia'])
        if not self.autoriza_elegido(reservado, b[-1]):
            return 1000.
        dorsal_a = self.dorsal_confirmado(reservado)
        dorsal_b = self.dorsal_confirmado(candidato)
        if dorsal_a is not None and dorsal_b is not None and dorsal_a != dorsal_b:
            return 1000.0
        mismo_dorsal = dorsal_a is not None and dorsal_a == dorsal_b
        if not mismo_dorsal and not self.evidencia_del_elegido(reservado, b[-1], b[-1].get('frame', -1)):
            return 1000.
        if not mismo_dorsal and self.salto_a_pista_ajena(reservado, b[-1], b[-1].get('frame', -1)):
            return 1000.
        piernas = 0. if mismo_dorsal else self.penalizar_piernas(reservado, b[-1])
        if piernas >= 1000.:
            return piernas
        paleta = b[-1].get('paleta_camiseta')
        diferencias = [diferencia_paletas(m['paleta_camiseta'], paleta)
                       for m in a[-8:] if paleta is not None and m.get('paleta_camiseta') is not None
                       and not m.get('ocluido')]
        costo_paleta = .06 * min(diferencias) if diferencias else 0.
        indumentaria = piernas if mismo_dorsal else piernas + self.penalizar_calzado(reservado, b[-1]) + costo_paleta
        actuales_reid = [m['reid'] for m in b if m.get('reid') is not None]
        similitud_profunda = None
        if actuales_reid:
            actual = np.mean(actuales_reid, axis=0)
            actual /= max(float(np.linalg.norm(actual)), 1e-8)
            similitud_profunda = self.similitud_reid(reservado, {'reid': actual})
        # Media de las observaciones nuevas y mejor vista historica por region.
        similitudes = []
        for region in ('cuerpo', 'shorts', 'cabeza', 'short_lateral', 'medias', 'zapatillas'):
            anteriores = [m.get('partes', {}).get(region) for m in a]
            actuales = [m.get('partes', {}).get(region) for m in b]
            anteriores = [v for v in anteriores if v is not None]
            actuales = [v for v in actuales if v is not None]
            if anteriores and actuales:
                actual = np.mean(actuales, axis=0)
                actual /= max(float(np.linalg.norm(actual)), 1e-8)
                valores = sorted(float(v @ actual) for v in anteriores)
                similitudes.append(float(np.mean(valores[-3:])))
        if len(similitudes) < 2 and not mismo_dorsal:
            return 1000.0
        regional = float(np.mean(similitudes)) if similitudes else 0.0
        if similitud_profunda is not None:
            if similitud_profunda < .65 or (regional < .65 and not mismo_dorsal):
                return 1000.0
            return .85 * (1 - similitud_profunda) + .15 * (1 - regional) + indumentaria - (.2 if mismo_dorsal else 0)
        vector = np.mean([m['vector'] for m in b], axis=0)
        vector /= max(float(np.linalg.norm(vector)), 1e-8)
        apariencia = max(float(m['vector'] @ vector) for m in a)
        if not mismo_dorsal and (regional < .88 or apariencia < .80):
            return 1000.0
        return .7 * (1 - regional) + .3 * (1 - apariencia) + indumentaria - (.2 if mismo_dorsal else 0)

    def recuperar(self, candidato, equipo, frame, competidores=()):
        """Busca un ID reservado compatible con la nueva pista candidata."""
        if self.conservador:
            recientes = list(candidato['historia'])[-3:]
            if [m['frame'] for m in recientes] != list(range(frame - 2, frame + 1)):
                return None
        ultima = candidato['historia'][-1]
        numero_actual = ultima.get('dorsal') if ultima.get('dorsal_verificado',False) and not ultima.get('ocluido',False) else None
        propietario = self.propietario_dorsal(equipo, numero_actual)
        if propietario is not None:
            if not self.autoriza_elegido(propietario, ultima):
                return None
            if any(self.dorsal_confirmado(rival) == numero_actual for rival in competidores):
                return None
            if propietario.get('asignado_frame') != frame and frame-propietario['historia'][-1]['frame'] > 2:
                return propietario
            return None
        perdidos = [t for t in self.tracks if t['id'] is not None and
                    t.get('asignado_frame') != frame and
                    frame - t['historia'][-1]['frame'] > 2]
        if self.conservador:
            perdidos = [t for t in perdidos
                        if self.recuperacion_cercana(t, ultima, frame)
                        or self.reaparicion_prioritaria(t, candidato, equipo, frame)]
        puntuados = sorted([(self.costo_reidentificacion(t, candidato, equipo), t)
                            for t in perdidos], key=lambda par: par[0])
        if self.reaparicion is not None and self.reaparicion.traza is not None:
            for costo, t in puntuados:
                if t['id'] == self.id_prioritario and self.autoriza_elegido(t, ultima):
                    self.reaparicion.anotar(ultima['raw_id'], costo_galeria=float(costo) if costo < 1000. else None,
                                            evaluada_en_galeria=True)
        usa_reid = any(m.get('reid') is not None for m in candidato['historia'])
        limite = (.105 if usa_reid else .065) if self.conservador else (.32 if usa_reid else .15)
        if not puntuados or puntuados[0][0] >= limite:
            return None
        # No adivinar entre dos companeros con apariencia indistinguible.
        if len(puntuados) > 1 and puntuados[1][0] - puntuados[0][0] < .025:
            return None
        costo, elegido = puntuados[0]
        if self.conservador or elegido['id'] == self.id_prioritario:
            if any(self.costo_reidentificacion(rival, candidato, equipo) < costo + .055
                   for rival in self.tracks if rival['id'] is not None and rival is not elegido):
                return None
            if any(self.costo_reidentificacion(elegido, rival, equipo) < costo + .055
                   for rival in competidores):
                return None
        return elegido

    def reaparicion_prioritaria(self, track, candidato, equipo, frame):
        if (track['id'] != self.id_prioritario or track['equipo'] != equipo
                or not track.get('espacio_valido', True)):
            return False
        ultima = track['historia'][-1]
        gap = frame - ultima['frame']
        if not 4 <= gap <= 2 * self.memoria:
            return False
        cerca = gap <= max(8, self.memoria // 2)
        cantidad = 3 if cerca else 5
        muestras = list(candidato['historia'])[-cantidad:]
        if [m['frame'] for m in muestras] != list(range(frame - cantidad + 1, frame + 1)):
            return False
        raw = muestras[-1]['raw_id']
        if raw < 0 or any(m['raw_id'] != raw or m.get('ocluido') for m in muestras):
            return False
        similitudes = [self.similitud_reid(track, m) for m in muestras]
        minimo, promedio = (.83, .89) if cerca else (.90, .94)
        if (any(s is None or s < minimo for s in similitudes)
                or np.mean(similitudes) < promedio):
            return False
        color = np.mean([np.minimum(ultima['histograma'], m['histograma']).sum() for m in muestras])
        if color < (.55 if cerca else .65):
            return False
        box = ultima['box']
        alto = max(1., box[3] - box[1])
        centro = self.centro(box)
        actual = self.centro(muestras[-1]['box'])
        if cerca:
            limpias = [m for m in track['historia'] if not m.get('ocluido')]
            if len(limpias) >= 2:
                a, b = limpias[-2:]
                velocidad = (self.centro(b['box']) - self.centro(a['box'])) / (b['frame'] - a['frame'])
                centro = centro + velocidad * min(gap, max(3, self.memoria // 9))
            return np.linalg.norm(actual - centro) / alto <= min(.85, .45 + .025 * gap)
        return np.linalg.norm(actual - centro) / alto <= min(2., .70 + .4 * gap / self.memoria)

    def recuperacion_cercana(self, track, deteccion, frame):
        if not track.get('espacio_valido', True):
            return False
        ultima = track['historia'][-1]
        gap = frame - ultima['frame']
        if not 5 < gap <= max(8, self.memoria // 2):
            return False
        alto = max(1., ultima['box'][3] - ultima['box'][1])
        distancia = np.linalg.norm(self.centro(deteccion['box']) - self.centro(ultima['box']))
        return distancia <= alto * min(.45, .30 + .012 * (gap - 6))
