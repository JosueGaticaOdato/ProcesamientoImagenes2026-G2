"""Costos de asociacion y controles de ambiguedad entre pistas."""
import numpy as np
from cancha.movimiento import centro_predicho
from identidad.similitud_color import afinidad_bhattacharyya, diferencia_paletas


class AsociacionPistas:
    """Reglas internas de SeguimientoJugadores."""

    def candidatos_actuales(self, pares, detecciones, frame):
        """Comparar pistas en el mismo cuadro antes de cambiar sus identidades."""
        candidatos = {}
        for i, j in pares:
            track = self.tracks[i]
            if track['id'] is not None:
                continue
            historia = [m for m in track['historia'] if m['frame'] > frame - self.ventana]
            deteccion = detecciones[j]
            historia.append(dict(deteccion, frame=frame))
            numero = self.dorsal_confirmado(track)
            if numero is None and deteccion.get('dorsal_verificado'):
                numero = deteccion.get('dorsal')
            candidatos[i] = {'historia': historia[-self.ventana:], 'dorsal_fijo': numero}
        return candidatos

    def costo_conservador(self, track, deteccion, frame):
        if deteccion.get('uniforme_contradictorio'):
            return 1000.
        if track['id'] is not None and track['id'] == self.id_prioritario:
            continuidad = self.continuidad_prioritaria(track, deteccion, frame)
            if continuidad is not None:
                return continuidad
        if deteccion.get('ocluido'):
            return 1000.
        if track['id'] is None:
            return self.costo(track, deteccion, frame)
        numero = self.dorsal_confirmado(track)
        dorsal = (numero is not None and deteccion.get('dorsal_verificado')
                  and deteccion.get('dorsal') == numero and track['equipo'] == deteccion['equipo'])
        if dorsal:
            return self.costo(track, deteccion, frame)
        if frame - track['historia'][-1]['frame'] > 5:
            return 1000.
        anterior = track['historia'][-1]['box']
        box = deteccion['box']
        proporcion = (box[3] - box[1]) / max(1., anterior[3] - anterior[1])
        if not .55 <= proporcion <= 1.8:
            return 1000.
        # En identidades confirmadas, comparar candidatos sin el sesgo del ID crudo.
        reid = self.similitud_reid(track, deteccion)
        if reid is not None and reid < .65:
            return 1000.
        if not self.raw_coincide(track, deteccion['raw_id'], frame):
            distancia = np.linalg.norm(self.centro(box) - self.centro(anterior))
            alto = max(1., anterior[3] - anterior[1])
            if frame - track['historia'][-1]['frame'] > 3 or distancia > .65 * alto:
                return 1000.
            if reid is not None and reid < .82:
                return 1000.
        return self.costo(track, dict(deteccion, raw_id=-1), frame)

    def continuidad_prioritaria(self, track, deteccion, frame):
        if not track.get('espacio_valido', True):
            return None
        historial = track['historia']
        ultimo = historial[-1]
        raw = deteccion['raw_id']
        dt = frame - ultimo['frame']
        if raw < 0 or raw != ultimo['raw_id'] or not self.raw_coincide(track, raw, frame):
            return None
        if not 1 <= dt <= min(15, max(6, self.memoria // 5)):
            return None
        if (track['equipo'] is not None and deteccion['equipo'] is not None
                and track['equipo'] != deteccion['equipo'] and deteccion.get('equipo_fuerte')):
            return None
        dorsal = self.dorsal_confirmado(track)
        if dorsal is not None and deteccion.get('dorsal_verificado') and deteccion.get('dorsal') != dorsal:
            return None
        box = deteccion['box']
        anterior = ultimo['box']
        alto = max(1., anterior[3] - anterior[1])
        if not .65 <= (box[3] - box[1]) / alto <= 1.55:
            return None
        limpias = [(m['frame'], m['box']) for m in historial if not m.get('ocluido')]
        prediccion = centro_predicho(limpias or [(ultimo['frame'], anterior)], frame)
        distancia = np.linalg.norm(self.centro(box) - prediccion) / alto
        if distancia > min(.70, .32 + .035 * dt):
            return None
        color = float(np.minimum(ultimo['histograma'], deteccion['histograma']).sum())
        reid = self.similitud_reid(track, deteccion)
        if deteccion.get('ocluido'):
            limpia = next((m['frame'] for m in reversed(historial) if not m.get('ocluido')), -100)
            if (dt > 2 or deteccion.get('solape', 1.) > .28
                    or frame - limpia > 3 or self.iou(anterior, box) < .5 or color < .68):
                return None
        elif (dt > 5 and (reid is None or reid < .82)) or (reid is not None and reid < .72):
            return None
        if color < .43:
            return None
        costo = self.costo(track, deteccion, frame)
        return costo if costo < .60 else None

    @staticmethod
    def asociaciones_inequivocas(costos, margen=.055, limite=.60):
        """Descarta pares sin ventaja clara sobre otra pista o deteccion.

        Evita que Hungarian convierta un cruce ambiguo en un cambio silencioso
        de identidad. La misma regla se usa para todos los jugadores.
        """
        costos_validos = costos.copy()
        for i, j in zip(*np.where(costos < limite)):
            fila = np.delete(costos[i], j)
            columna = np.delete(costos[:, j], i)
            if min(fila.min(initial=1000.), columna.min(initial=1000.)) - costos[i, j] < margen:
                costos_validos[i, j] = 1000.
        return costos_validos

    @staticmethod
    def columnas_con_identidad_ambigua(costos, margen=.055, limite=.85):
        """Detecta detecciones que encajan casi igual con dos IDs confirmados."""
        ambiguas = set()
        for columna in range(costos.shape[1]):
            candidatos = np.sort(costos[:, columna][costos[:, columna] < limite])
            if len(candidatos) > 1 and candidatos[1] - candidatos[0] < margen:
                ambiguas.add(columna)
        return ambiguas

    def costo(self, track, deteccion, frame):
        if not self.autoriza_elegido(track, deteccion):
            return 1000.
        numero = deteccion.get('dorsal')
        if deteccion.get('dorsal_verificado', False) and numero is not None and not deteccion.get('ocluido',False):
            propietario = self.propietario_dorsal(deteccion['equipo'], numero)
            if track['id'] is not None and propietario is not None and propietario is not track:
                return 1000.0
            referencia = self.dorsal_confirmado(track)
            if referencia is not None and referencia != numero:
                return 1000.0
            if referencia == numero and track['equipo'] is not None and track['equipo'] == deteccion['equipo']:
                similitud = self.similitud_reid(track, deteccion)
                if similitud is not None and similitud < .40:
                    return 1000.0
                distancia = np.linalg.norm(self.centro(track['historia'][-1]['box']) - self.centro(deteccion['box']))
                return .02 + .01 * min(2., distancia / max(40., deteccion['box'][3]-deteccion['box'][1]))
        if self.salto_a_pista_ajena(track, deteccion, frame):
            return self.anotar_asociacion(track, deteccion, 'pista_ajena')
        if not self.evidencia_del_elegido(track, deteccion, frame):
            return self.anotar_asociacion(track, deteccion, 'evidencia_debil')
        if not track.get('espacio_valido', True):
            return self.anotar_asociacion(track, deteccion, 'corte_camara')
        historia = list(track['historia'])
        ultimo = historia[-1]
        dt = frame - ultimo['frame']
        mismo_raw = self.raw_coincide(track, deteccion['raw_id'], frame)
        dorsal = self.dorsal_confirmado(track)
        mismo_dorsal = dorsal is not None and dorsal == deteccion.get('dorsal')
        # Un ID reservado no debe quedar irrecuperable tras tres segundos.
        recuperacion = dt > self.memoria
        if recuperacion and not (mismo_dorsal or mismo_raw):
            return self.anotar_asociacion(track, deteccion, 'fuera_de_memoria')
        velocidad = np.zeros(2)
        if len(historia) > 1:
            # Ventana corta para responder a aceleraciones y cambios de direccion.
            primero = historia[max(0, len(historia) - 3)]
            velocidad = (self.centro(ultimo['box']) - self.centro(primero['box'])) / max(
                1, ultimo['frame'] - primero['frame'])
        prediccion = self.centro(ultimo['box']) + velocidad * min(dt, self.ventana)
        escala = max(40.0, ultimo['box'][3] - ultimo['box'][1])
        distancia = np.linalg.norm(self.centro(deteccion['box']) - prediccion) / escala
        apariencia = np.mean([
            float(np.dot(m['vector'], deteccion['vector'])) for m in historia
        ])
        color = np.mean([
            np.minimum(m['histograma'], deteccion['histograma']).sum() for m in historia
        ])
        protegido = self.reaparicion is not None and track['id'] is not None and track['id'] == self.id_prioritario
        reid = self.similitud_reid(track, deteccion, incluir_galeria=protegido)
        if reid is not None and reid < .40:
            return self.anotar_asociacion(track, deteccion, 'reid_incompatible')
        costo_reid = .35 * (1 - reid) if reid is not None else 0.0
        contrarios_visibles = sum(m.get('equipo') is not None and m['equipo'] != track['equipo']
                                 and not m.get('ocluido',False) for m in historia[-8:])
        if track['id'] is not None and reid is not None and reid < .75 and color < .5 and contrarios_visibles >= 5:
            return 1000.0
        if reid is not None and track['id'] is not None:
            rivales = [self.similitud_reid(t, deteccion) for t in self.tracks
                       if t is not track and t['id'] is not None
                       and t.get('anclas')]
            rivales = [s for s in rivales if s is not None]
            continuidad_aislada = protegido and self.reaparicion.continuidad_aislada
            if (rivales and max(rivales) >= .80 and max(rivales) - reid >= .08
                    and not continuidad_aislada
                    and not self.continuidad_limpia_del_elegido(track, deteccion, frame)):
                return self.anotar_asociacion(track, deteccion, 'similar_a_rival')
        proporcion = (deteccion['box'][3] - deteccion['box'][1]) / escala
        opuesto = (track['equipo'] is not None and deteccion['equipo'] is not None
                   and track['equipo'] != deteccion['equipo']
                   and deteccion.get('equipo_fuerte', False))
        # Continuidad corta: no exigir apariencia nueva ni diez votos otra vez.
        continuo = mismo_raw and dt <= 15 and distancia <= 1.5 and .5 <= proporcion <= 2.0
        limite_movimiento = min(3.0, 1.4 + .20 * dt) if mismo_raw else min(2.5, 1.0 + .15 * dt)
        indumentaria = 0.
        if track['id'] is not None and not opuesto and (continuo or recuperacion or distancia <= limite_movimiento):
            piernas = self.penalizar_piernas(track, deteccion)
            if piernas >= 1000.:
                return self.anotar_asociacion(track, deteccion, 'piernas_distintas')
            indumentaria = piernas + self.penalizar_calzado(track, deteccion)
        afinidad = afinidad_bhattacharyya(ultimo['histograma'], deteccion['histograma'])
        costo_color = 1. - min(1., .70 * color + .30 * afinidad)
        # La paleta HSV complementa el costo y no sustituye los filtros de equipo.
        anterior_paleta, actual_paleta = ultimo.get('paleta_camiseta'), deteccion.get('paleta_camiseta')
        cambio_paleta = diferencia_paletas(anterior_paleta, actual_paleta)
        if protegido and self.reaparicion.traza is not None:
            self.reaparicion.anotar(deteccion['raw_id'], afinidad_hsv=afinidad,
                                    distancia_paleta=cambio_paleta if anterior_paleta is not None and actual_paleta is not None else None)
        indumentaria += .06 * cambio_paleta
        if continuo:
            if opuesto and (color < .35 or track.get('contrarios', 0) >= 2):
                return 1000.0
            regiones = [1 - float(a @ deteccion['partes'][nombre])
                        for nombre, a in (ultimo.get('partes') or {}).items()
                        if nombre in deteccion.get('partes', {})]
            regional_rapido = float(np.mean(regiones)) if regiones else 0.0
            return (.25 * min(distancia, 1.0) + .10 * costo_color
                    + .15 * regional_rapido + costo_reid + indumentaria + (.15 if opuesto else 0))
        if track['id'] is not None and deteccion.get('uniforme_contradictorio', False):
            return 1000.0
        # El ID local del tracker solo aporta una pista, nunca define la identidad.
        bono = 0.18 if mismo_raw else 0.0
        solapamiento = self.iou(ultimo['box'], deteccion['box'])
        apariencia_minima = .35 if dt <= 3 and solapamiento >= .35 else .50
        if reid is not None and reid >= .75:
            apariencia_minima = .25
        if (not recuperacion and distancia > limite_movimiento) or apariencia < apariencia_minima:
            motivo = 'distancia' if not recuperacion and distancia > limite_movimiento else 'evidencia_debil'
            return self.anotar_asociacion(track, deteccion, motivo)
        penalizacion_equipo = 0.0
        if track['equipo'] is not None and deteccion['equipo'] is not None:
            if track['equipo'] != deteccion['equipo']:
                if deteccion.get('equipo_fuerte', False):
                    return 1000.0
                # Un voto ruidoso no rompe una identidad con continuidad espacial.
                penalizacion_equipo = .35
                if recuperacion or not mismo_raw:
                    return 1000.0
        # Comparar cada region solo cuando ambos frames tienen un recorte util.
        distancias_regiones = []
        for region, peso in [('cuerpo', .45), ('shorts', .35), ('cabeza', .20),
                             ('short_lateral', .12), ('medias', .15), ('zapatillas', .22)]:
            actual = deteccion.get('partes', {}).get(region)
            anteriores = [m.get('partes', {}).get(region) for m in historia]
            anteriores = [v for v in anteriores if v is not None]
            if actual is not None and anteriores:
                similitud = np.mean([float(np.dot(v, actual)) for v in anteriores])
                distancias_regiones.append((peso, 1 - np.clip(similitud, -1, 1)))
        regional = (sum(p * d for p, d in distancias_regiones) /
                    sum(p for p, _ in distancias_regiones)) if distancias_regiones else 1 - apariencia
        if recuperacion:
            if not distancias_regiones or regional > .12 or apariencia < .85:
                return 1000.0
            distancia = 0.5
        dorsal = self.dorsal_confirmado(track)
        lectura = deteccion.get('dorsal')
        # Una lectura individual ayuda, pero nunca veta una asociacion por si sola.
        penalizacion_dorsal = 0.0
        if dorsal is not None and lectura is not None:
            penalizacion_dorsal = -.15 if dorsal == lectura else .25
        # Durante continuidad de la pista local amortiguar errores de extrapolacion.
        distancia_costo = min(distancia, 1.0) if mismo_raw and dt <= 3 else distancia
        return (.40 * distancia_costo + .15 * (1 - apariencia) + .10 * costo_color
                + .35 * regional + costo_reid + indumentaria + penalizacion_dorsal + penalizacion_equipo - bono)
