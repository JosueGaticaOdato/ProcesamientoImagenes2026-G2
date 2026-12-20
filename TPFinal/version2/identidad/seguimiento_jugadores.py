"""Asocia detecciones con identidades logicas y mantiene historial, equipo y dorsal. Usa NumPy y asignacion lineal de SciPy; compara movimiento y apariencia y aplica compensacion de camara."""
from collections import Counter, deque

import numpy as np
from scipy.optimize import linear_sum_assignment
from video.movimiento_camara import centro_predicho, trasladar_caja


class SeguimientoJugadores:
    def __init__(self, ventana=10, memoria=90, conservador=False, verificar_elegido=False, *, fps=None):
        self.ventana = ventana
        self.memoria = memoria
        self.limite_dorsal = 3 * fps if fps is not None else memoria
        self.tracks = []
        self.recuperaciones = 0
        self.propietarios_raw = {}
        self.pendientes = {}
        self.id_prioritario = None
        self.id_individual = None
        self.conservador = conservador
        self.verificar_elegido = verificar_elegido

    @staticmethod
    def centro(box):
        return (box[:2] + box[2:]) / 2

    @staticmethod
    def iou(a, b):
        lados = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
        inter = float(np.prod(lados))
        union = float(np.prod(a[2:] - a[:2]) + np.prod(b[2:] - b[:2]) - inter)
        return inter / max(union, 1e-8)

    @classmethod
    def indices_sin_duplicados(cls, cajas, confianzas, equipos=None, umbral=.65):
        """Una misma persona no debe consumir dos IDs por recuadros duplicados.

        No fusionar por geometria si se observaron equipos distintos o desconocidos.
        """
        elegidos = []
        for i in sorted(range(len(cajas)), key=lambda k: -float(confianzas[k])):
            duplicado = any(
                (equipos is None or (equipos[i] is not None and equipos[i] == equipos[j]))
                and cls.iou(cajas[i], cajas[j]) > umbral for j in elegidos)
            if not duplicado:
                elegidos.append(i)
        return sorted(elegidos)

    def raw_coincide(self, track, raw_id, frame):
        if raw_id < 0:
            return False
        propietario = self.propietarios_raw.get(raw_id)
        if track['id'] is not None and propietario is not None and propietario != track['id']:
            return False
        ultimo = track['historia'][-1]
        return (ultimo['raw_id'] == raw_id or
                frame - track.get('aliases', {}).get(raw_id, -1000000) <= self.memoria)

    def salto_a_pista_ajena(self, track, deteccion, frame):
        """Evita que cualquier ID confirmado salte a otra pista lejana."""
        if track['id'] is None or not track.get('espacio_valido', True):
            return False
        propietario = self.propietarios_raw.get(deteccion['raw_id'])
        if propietario is None or propietario == track['id']:
            return False
        ultimo = track['historia'][-1]
        if not 0 < frame - ultimo['frame'] <= min(10, self.ventana):
            return False
        alto = max(1., ultimo['box'][3] - ultimo['box'][1])
        distancia = np.linalg.norm(self.centro(deteccion['box']) - self.centro(ultimo['box']))
        return distancia > 2.5 * alto

    def continuidad_limpia_del_elegido(self, track, deteccion, frame):
        """Reconoce la misma caja en cuadros adyacentes cuando sigue bien delimitada."""
        if not self.verificar_elegido or self.id_prioritario is None or track['id'] != self.id_prioritario:
            return False
        ultimo = track['historia'][-1]
        return (track.get('espacio_valido', True) and frame == ultimo['frame'] + 1
                and deteccion['raw_id'] >= 0 and deteccion['raw_id'] == ultimo['raw_id']
                and track['equipo'] in (0, 1) and deteccion['equipo'] == track['equipo']
                and not deteccion.get('ocluido') and not ultimo.get('ocluido')
                and not deteccion.get('uniforme_contradictorio')
                and self.iou(ultimo['box'], deteccion['box']) >= .70)

    def evidencia_del_elegido(self, track, deteccion, frame):
        """Exige una apariencia distintiva cuando se pierde la continuidad local."""
        if not self.verificar_elegido or self.id_prioritario is None or track['id'] != self.id_prioritario:
            return True
        ultimo = track['historia'][-1]
        continuidad = (deteccion['raw_id'] >= 0 and deteccion['raw_id'] == ultimo['raw_id']
                       and frame == ultimo['frame'] + 1)
        consecutiva = continuidad and frame - ultimo['frame'] == 1
        propio = self.similitud_reid(track, deteccion)
        # Permitir volver a evaluar candidatos tras perder continuidad; el margen
        # frente a compañeros sigue evitando reasignaciones ambiguas.
        if not consecutiva and (deteccion.get('ocluido') or propio is None or propio < .78):
            return False
        if consecutiva and self.continuidad_limpia_del_elegido(track, deteccion, frame):
            return True
        if propio is None:
            return consecutiva
        rivales = [self.similitud_reid(t, deteccion) for t in self.tracks
                   if t is not track and t['id'] is not None and t['equipo'] == track['equipo']]
        rival = max((s for s in rivales if s is not None), default=-1.)
        if consecutiva:
            return propio >= .77 or rival - propio < .08
        return propio - rival >= .04

    def separar_elegido_del_fondo(self, track, detecciones, frame):
        """Recupera la caja del primer plano cuando el tracker mezcla jugadores."""
        if not self.verificar_elegido or track['id'] != self.id_prioritario or track['equipo'] not in (0, 1):
            return None
        ultimo = track['historia'][-1]
        if not track.get('espacio_valido', True) or not 1 <= frame - ultimo['frame'] <= 2:
            return None
        mezcla = next((d for d in detecciones if d['raw_id'] == ultimo['raw_id']
                       and d.get('ocluido') and d.get('equipo_fuerte')
                       and d['equipo'] == 1 - track['equipo']), None)
        if mezcla is None:
            return None
        grande = mezcla['box']
        alto = grande[3] - grande[1]
        dorsal = self.dorsal_confirmado(track)
        pie_previo = np.array([(ultimo['box'][0] + ultimo['box'][2]) / 2, ultimo['box'][3]])
        candidatos = []
        for d in detecciones:
            if (d['raw_id'] < 0 or d['raw_id'] == mezcla['raw_id'] or d['equipo'] != track['equipo']
                    or not d.get('equipo_fuerte') or d.get('uniforme_contradictorio')
                    or (d.get('dorsal_verificado') and dorsal is not None and d.get('dorsal') != dorsal)):
                continue
            caja = d['box']
            pie = np.array([(caja[0] + caja[2]) / 2, caja[3]])
            iou = self.iou(caja, grande)
            distancia = np.linalg.norm(pie - pie_previo)
            delante = caja[1] - grande[1] >= .15 * alto and distancia <= .12 * alto and iou >= .35
            al_costado = (d['raw_id'] not in self.propietarios_raw
                          and max(grande[0] - caja[0], caja[2] - grande[2]) >= .12 * alto
                          and abs(pie[1] - pie_previo[1]) <= .08 * alto
                          and distancia <= .25 * alto and iou >= .25)
            if delante or al_costado:
                candidatos.append(d)
        return candidatos[0] if len(candidatos) == 1 else None

    def conocido(self, raw_id, box, frame):
        for track in self.tracks:
            if track['id'] is None or not track.get('espacio_valido', True):
                continue
            ultimo = track['historia'][-1]
            dt = frame - ultimo['frame']
            if dt > 15:
                continue
            alto = max(1., ultimo['box'][3] - ultimo['box'][1])
            proporcion = (box[3] - box[1]) / alto
            distancia = np.linalg.norm(self.centro(box) - self.centro(ultimo['box'])) / alto
            raw_familiar = self.raw_coincide(track, raw_id, frame)
            geometria_cercana = (dt <= 3 and distancia <= .6
                                and self.iou(ultimo['box'], box) >= .35)
            if (raw_familiar or geometria_cercana) and .5 <= proporcion <= 2.0 and distancia <= 2.0:
                return True
        return False

    def cambio_de_plano(self):
        self.tracks = [t for t in self.tracks if t['id'] is not None]
        self.propietarios_raw.clear()
        self.pendientes.clear()
        for track in self.tracks:
            track['espacio_valido'] = False
            track['aliases'] = {}

    def predecir(self, frame, ancho, alto, visibles, max_frames=5):
        ids_visibles = {d['jugador_id'] for d in visibles}
        predicciones = []
        for track in self.tracks:
            if track['id'] is None or track['id'] in ids_visibles or not track.get('espacio_valido', True):
                continue
            historia = list(track['historia'])
            ultimo = historia[-1]
            gap = frame - ultimo['frame']
            if not 1 <= gap <= max_frames:
                continue
            velocidad = np.zeros(2)
            if len(historia) >= 2:
                primero = historia[max(0, len(historia) - 3)]
                velocidad = (self.centro(ultimo['box']) - self.centro(primero['box'])) / max(
                    1, ultimo['frame'] - primero['frame'])
            box = ultimo['box'].copy() + np.tile(velocidad * gap, 2)
            box[[0, 2]] = np.clip(box[[0, 2]], 0, ancho - 1)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, alto - 1)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if any(self.iou(box, d['box']) > .5 for d in visibles):
                continue
            predicciones.append(dict(ultimo, box=box, jugador_id=track['id'],
                                     equipo=track['equipo'], dorsal=self.dorsal_confirmado(track),
                                     frames_predichos=gap))
        return predicciones

    def compensar_camara(self, matriz):
        if matriz is None:
            return
        vistos = set()
        for track in self.tracks:
            for muestra in track['historia']:
                if id(muestra) in vistos:
                    continue
                vistos.add(id(muestra))
                muestra['box'] = trasladar_caja(muestra['box'], matriz)

    @staticmethod
    def dorsal_confirmado(track):
        if track.get('dorsal_fijo') is not None:
            return track['dorsal_fijo']
        votos = Counter(track.get('dorsales', []))
        if not votos:
            return None
        numero, cantidad = votos.most_common(1)[0]
        return numero if cantidad >= 3 and cantidad / sum(votos.values()) >= .8 else None

    def propietario_dorsal(self, equipo, numero):
        if equipo is None or numero is None:
            return None
        coincidencias = [t for t in self.tracks if t['id'] is not None and
                         t['equipo'] == equipo and self.dorsal_confirmado(t) == numero]
        return coincidencias[0] if len(coincidencias) == 1 else None

    def prioridad_dorsal(self, deteccion, frame):
        elegido = self.id_individual if self.id_individual is not None else self.id_prioritario
        if elegido is None:
            return 0, 0.
        objetivo = next((t for t in self.tracks if t['id'] == elegido), None)
        if objetivo is None:
            return 0, 0.
        equipo = deteccion['equipo']
        if objetivo['equipo'] is not None and equipo != objetivo['equipo']:
            return 0, 0.
        ultima = objetivo['historia'][-1]
        gap = frame - ultima['frame']
        raw = deteccion['raw_id']
        similitud = self.similitud_reid(objetivo, deteccion)
        dorsal = self.dorsal_confirmado(objetivo)
        if (objetivo.get('espacio_valido', True) and gap <= 2
                and raw == ultima['raw_id'] and self.raw_coincide(objetivo, raw, frame)
                and self.iou(ultima['box'], deteccion['box']) >= .25
                and (similitud is None or similitud >= .65)):
            return (2, similitud or 0.) if dorsal is None else (0, 0.)
        if dorsal is None or equipo is None or (objetivo.get('espacio_valido', True) and gap <= 2):
            return 0, 0.
        propietario = self.propietarios_raw.get(raw)
        rival = next((t for t in self.tracks if t['id'] == propietario), None) if propietario is not None else None
        if rival is not None and rival is not objetivo and self.dorsal_confirmado(rival) not in (None, dorsal):
            return 0, 0.
        return (1, similitud) if similitud is not None and similitud >= .70 else (0, 0.)

    @staticmethod
    def similitud_reid(track, deteccion):
        actual = deteccion.get('reid')
        if actual is None:
            return None
        referencias = list(track.get('anclas', [])) + list(track.get('vistas_dorsal', []))
        if not referencias:
            historia = list(track.get('galeria', [])) or list(track['historia'])
            referencias = [m['reid'] for m in historia if m.get('reid') is not None]
        if not referencias:
            return None
        return float(max(v @ actual for v in referencias))

    def memoria_confiable(self, track, deteccion):
        if (deteccion.get('dorsal_verificado', False) and deteccion.get('dorsal') is not None
                and deteccion['dorsal'] == self.dorsal_confirmado(track)
                and deteccion.get('equipo') == track['equipo']):
            return True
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
        dorsal_a = self.dorsal_confirmado(reservado)
        dorsal_b = self.dorsal_confirmado(candidato)
        if dorsal_a is not None and dorsal_b is not None and dorsal_a != dorsal_b:
            return 1000.0
        mismo_dorsal = dorsal_a is not None and dorsal_a == dorsal_b
        # La fusión de pistas debe respetar la misma reserva que la matriz
        # de asignación, incluso si la galería visual es casi idéntica.
        if dorsal_a is not None and not mismo_dorsal and (
                not reservado.get('espacio_valido', True)
                or b[-1]['frame'] - reservado['historia'][-1]['frame'] > self.limite_dorsal):
            return 1000.
        if dorsal_a is not None and b[-1].get('dorsal_repetido') not in (None, dorsal_a):
            return 1000.
        if mismo_dorsal:
            similitud = self.similitud_reid(reservado, b[-1])
            if similitud is not None and similitud < .40:
                return 1000.
        if not mismo_dorsal and not self.evidencia_del_elegido(reservado, b[-1], b[-1].get('frame', -1)):
            return 1000.
        if not mismo_dorsal and self.salto_a_pista_ajena(reservado, b[-1], b[-1].get('frame', -1)):
            return 1000.
        actuales_reid = [m['reid'] for m in b if m.get('reid') is not None]
        similitud_profunda = None
        if actuales_reid:
            actual = np.mean(actuales_reid, axis=0)
            actual /= max(float(np.linalg.norm(actual)), 1e-8)
            similitud_profunda = self.similitud_reid(reservado, {'reid': actual})
        # Media de las observaciones nuevas y mejor vista historica por region.
        similitudes = []
        for region in ('cuerpo', 'shorts', 'cabeza', 'short_lateral', 'medias', 'zapatillas',
                       'pose_torso', 'pose_piernas'):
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
            if similitud_profunda < .58 or (regional < .52 and not mismo_dorsal):
                return 1000.0
            return .85 * (1 - similitud_profunda) + .15 * (1 - regional) - (.2 if mismo_dorsal else 0)
        vector = np.mean([m['vector'] for m in b], axis=0)
        vector /= max(float(np.linalg.norm(vector)), 1e-8)
        apariencia = max(float(m['vector'] @ vector) for m in a)
        if not mismo_dorsal and (regional < .72 or apariencia < .68):
            return 1000.0
        return .7 * (1 - regional) + .3 * (1 - apariencia) - (.2 if mismo_dorsal else 0)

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
            similitud = self.similitud_reid(propietario, ultima)
            if similitud is not None and similitud < .40:
                return None
            if ultima.get('equipo') != equipo:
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
        usa_reid = any(m.get('reid') is not None for m in candidato['historia'])
        limite = (.16 if usa_reid else .10) if self.conservador else (.34 if usa_reid else .20)
        if not puntuados or puntuados[0][0] >= limite:
            return None
        # No adivinar entre dos companeros con apariencia indistinguible.
        if len(puntuados) > 1 and puntuados[1][0] - puntuados[0][0] < .04:
            return None
        if self.conservador:
            costo, elegido = puntuados[0]
            if any(self.costo_reidentificacion(rival, candidato, equipo) < costo + .055
                   for rival in self.tracks if rival['id'] is not None and rival is not elegido):
                return None
            if any(self.costo_reidentificacion(elegido, rival, equipo) < costo + .055
                   for rival in competidores):
                return None
        return puntuados[0][1]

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
        numero = deteccion.get('dorsal')
        referencia = self.dorsal_confirmado(track)
        if track['id'] is not None and referencia is not None:
            if deteccion.get('equipo_fuerte') and deteccion['equipo'] not in (None, track['equipo']):
                return 1000.
            if deteccion.get('dorsal_repetido') not in (None, referencia):
                return 1000.
            if frame - track['historia'][-1]['frame'] > self.limite_dorsal and not (
                    deteccion.get('dorsal_verificado') and numero == referencia
                    and deteccion['equipo'] == track['equipo'] and not deteccion.get('ocluido')):
                return 1000.
        if deteccion.get('dorsal_verificado', False) and numero is not None and not deteccion.get('ocluido',False):
            propietario = self.propietario_dorsal(deteccion['equipo'], numero)
            if track['id'] is not None and propietario is not None and propietario is not track:
                return 1000.0
            if referencia is not None and referencia != numero:
                return 1000.0
            if referencia == numero and track['equipo'] is not None and track['equipo'] == deteccion['equipo']:
                similitud = self.similitud_reid(track, deteccion)
                if similitud is not None and similitud < .40:
                    return 1000.0
                distancia = np.linalg.norm(self.centro(track['historia'][-1]['box']) - self.centro(deteccion['box']))
                return .02 + .01 * min(2., distancia / max(40., deteccion['box'][3]-deteccion['box'][1]))
        if self.salto_a_pista_ajena(track, deteccion, frame):
            return 1000.
        if not self.evidencia_del_elegido(track, deteccion, frame):
            return 1000.
        if not track.get('espacio_valido', True):
            return 1000.0
        historia = list(track['historia'])
        ultimo = historia[-1]
        dt = frame - ultimo['frame']
        mismo_raw = self.raw_coincide(track, deteccion['raw_id'], frame)
        dorsal = self.dorsal_confirmado(track)
        mismo_dorsal = dorsal is not None and dorsal == deteccion.get('dorsal')
        # Un ID reservado no debe quedar irrecuperable tras tres segundos.
        recuperacion = dt > self.memoria
        if recuperacion and not (mismo_dorsal or mismo_raw):
            return 1000.0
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
        reid = self.similitud_reid(track, deteccion)
        if reid is not None and reid < .40:
            return 1000.0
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
            if (rivales and max(rivales) >= .80 and max(rivales) - reid >= .08
                    and not self.continuidad_limpia_del_elegido(track, deteccion, frame)):
                return 1000.0
        proporcion = (deteccion['box'][3] - deteccion['box'][1]) / escala
        opuesto = (track['equipo'] is not None and deteccion['equipo'] is not None
                   and track['equipo'] != deteccion['equipo']
                   and deteccion.get('equipo_fuerte', False))
        # Continuidad corta: no exigir apariencia nueva ni diez votos otra vez.
        continuo = mismo_raw and dt <= 15 and distancia <= 1.5 and .5 <= proporcion <= 2.0
        if continuo:
            if opuesto and (color < .35 or track.get('contrarios', 0) >= 2):
                return 1000.0
            regiones = [1 - float(a @ deteccion['partes'][nombre])
                        for nombre, a in (ultimo.get('partes') or {}).items()
                        if nombre in deteccion.get('partes', {})]
            regional_rapido = float(np.mean(regiones)) if regiones else 0.0
            return (.25 * min(distancia, 1.0) + .1 * (1 - color)
                    + .15 * regional_rapido + costo_reid + (.15 if opuesto else 0))
        if track['id'] is not None and deteccion.get('uniforme_contradictorio', False):
            return 1000.0
        # El ID local del tracker solo aporta una pista, nunca define la identidad.
        bono = 0.18 if mismo_raw else 0.0
        limite_movimiento = min(3.0, 1.4 + 0.20 * dt) if mismo_raw else min(2.5, 1.0 + 0.15 * dt)
        solapamiento = self.iou(ultimo['box'], deteccion['box'])
        apariencia_minima = .35 if dt <= 3 and solapamiento >= .35 else .50
        if reid is not None and reid >= .75:
            apariencia_minima = .25
        if (not recuperacion and distancia > limite_movimiento) or apariencia < apariencia_minima:
            return 1000.0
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
                             ('short_lateral', .12), ('medias', .15), ('zapatillas', .22),
                             ('pose_torso', .30), ('pose_piernas', .30)]:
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
        return (.40 * distancia_costo + .15 * (1 - apariencia) + .10 * (1 - color)
                + .35 * regional + costo_reid + penalizacion_dorsal + penalizacion_equipo - bono)

    def confirmar_pendiente(self, clave, objetivo=None):
        track = self.pendientes.get(clave)
        if track is None or track['id'] is not None:
            return None
        muestra = track['historia'][-1]
        frame, raw = muestra['frame'], muestra['raw_id']
        equipo = muestra['equipo']
        propietario = self.propietarios_raw.get(raw) if raw >= 0 else None
        dorsal = self.propietario_dorsal(equipo, self.dorsal_confirmado(track))
        if dorsal is not None:
            if propietario is not None and propietario != dorsal['id']:
                return None
            propietario = dorsal['id']
        if propietario is not None and propietario != objetivo:
            return None
        if objetivo is None:
            track['id'] = max((t['id'] or 12 for t in self.tracks), default=12) + 1
            track['equipo'] = equipo
            elegido = track
        else:
            elegido = next((t for t in self.tracks if t['id'] == objetivo), None)
            if (elegido is None or elegido.get('asignado_frame') == frame
                    or (equipo is not None and elegido['equipo'] is not None
                        and equipo != elegido['equipo'] and muestra.get('equipo_fuerte'))
                    or (self.dorsal_confirmado(track) is not None
                        and self.dorsal_confirmado(elegido) is not None
                        and self.dorsal_confirmado(track) != self.dorsal_confirmado(elegido))):
                return None
            elegido['historia'] = track['historia']
            elegido['aliases'] = track['aliases']
            elegido['espacio_valido'] = True
            self.tracks = [t for t in self.tracks if t is not track]
        if not elegido['galeria']:
            elegido['galeria'].append(muestra)
        elegido['asignado_frame'] = frame
        self.fijar_ancla(elegido)
        if raw >= 0:
            self.propietarios_raw[raw] = elegido['id']
        del self.pendientes[clave]
        return dict(muestra, jugador_id=elegido['id'], equipo=elegido['equipo'],
                    dorsal=self.dorsal_confirmado(elegido))

    def seleccionables_pendientes(self):
        return [dict(t['historia'][-1], clave_pendiente=clave)
                for clave, t in self.pendientes.items()]

    def coincidencias_dorsal_individual(self, detecciones):
        """Busca el dorsal confirmado del jugador seleccionado antes de evaluar apariencia."""
        if self.id_individual is None:
            return None, []
        indice = next((i for i, t in enumerate(self.tracks) if t['id'] == self.id_individual), None)
        if indice is None:
            return None, []
        objetivo = self.tracks[indice]
        dorsal = self.dorsal_confirmado(objetivo)
        if dorsal is None:
            return None, []
        equipo = objetivo['equipo']
        coincidencias = [j for j, d in enumerate(detecciones)
                         if d.get('dorsal_verificado') and d.get('dorsal') == dorsal and not d.get('ocluido')
                         and (equipo is None or not d.get('equipo_fuerte') or d['equipo'] == equipo)]
        return indice, coincidencias

    def actualizar(self, detecciones, frame, permitir_seleccion=False):
        """Asocia primero las identidades confirmadas y después las pistas candidatas."""
        self.pendientes.clear()
        if self.conservador:
            detecciones = [d for d in detecciones
                           if not d.get('uniforme_contradictorio')
                           and (not d.get('ocluido') or
                                (self.id_prioritario is not None and d.get('solape', 1.) <= .28))]
        # Los IDs confirmados quedan reservados incluso cuando desaparecen.
        self.tracks = [t for t in self.tracks if t['id'] is not None or
                       frame - t['historia'][-1]['frame'] < self.ventana]
        pares = []
        detecciones_ambiguas = set()
        # Primero recuperar confirmados; los candidatos no les roban detecciones.
        disponibles = list(range(len(detecciones)))
        elegido_dorsal, coincidencias = self.coincidencias_dorsal_individual(detecciones)
        dorsal_ambiguo = len(coincidencias) > 1
        if len(coincidencias) == 1:
            columna = coincidencias[0]
            pares.append((elegido_dorsal, columna))
            disponibles.remove(columna)
        elif not dorsal_ambiguo:
            elegido_dorsal = None
        for confirmados in (True, False):
            indices = [i for i, t in enumerate(self.tracks)
                       if (t['id'] is not None) == confirmados and i != elegido_dorsal]
            if not indices or not disponibles:
                continue
            calcular_costo = self.costo_conservador if self.conservador else self.costo
            costos = np.array([[calcular_costo(self.tracks[i], detecciones[j], frame)
                                for j in disponibles] for i in indices])
            if confirmados and not self.conservador and self.id_prioritario is not None:
                for fila, i in enumerate(indices):
                    separada = self.separar_elegido_del_fondo(self.tracks[i], detecciones, frame)
                    if separada is not None:
                        columna = next(k for k, j in enumerate(disponibles) if detecciones[j] is separada)
                        costos[fila, columna] = -.20
            # Columnas ficticias permiten no asignar sin distorsionar otros pares.
            limite = .60 if self.conservador and confirmados else .85
            if confirmados:
                ambiguas_locales = self.columnas_con_identidad_ambigua(costos, limite=limite)
                detecciones_ambiguas.update(disponibles[j] for j in ambiguas_locales)
                costos = self.asociaciones_inequivocas(costos, limite=limite)
            matriz = np.concatenate([costos, np.full((len(indices), len(indices)), limite)], axis=1)
            filas, columnas = linear_sum_assignment(matriz)
            nuevos = [(indices[int(i)], disponibles[int(j)]) for i, j in zip(filas, columnas)
                      if j < len(disponibles) and costos[i, j] < limite]
            pares.extend(nuevos)
            usados = {j for _, j in nuevos}
            disponibles = [j for j in disponibles if j not in usados]
        asignados = {j for _, j in pares}
        for j in range(len(detecciones)):
            if (j not in asignados and j not in detecciones_ambiguas
                    and (not self.conservador or not detecciones[j].get('ocluido'))):
                self.tracks.append({'id': None, 'equipo': None,
                                    'historia': deque(maxlen=self.ventana),
                                    'galeria': deque(maxlen=40),
                                    'dorsales': deque(maxlen=30), 'aliases': {},
                                    'espacio_valido': True, 'contrarios': 0, 'anclas': []})
                pares.append((len(self.tracks) - 1, j))
        visibles = []
        for i, _ in pares:
            self.tracks[i]['asignado_frame'] = frame
        candidatos = self.candidatos_actuales(pares, detecciones, frame) if self.conservador else {}
        for i, j in pares:
            track, deteccion = self.tracks[i], detecciones[j]
            anterior = track['historia'][-1] if track['historia'] else None
            if not track.get('espacio_valido', True):
                track['historia'].clear()
                track['espacio_valido'] = True
            muestra = dict(deteccion, frame=frame)
            opuesto = (track['equipo'] is not None and deteccion['equipo'] is not None
                       and track['equipo'] != deteccion['equipo']
                       and deteccion.get('equipo_fuerte', False))
            dudosa = (deteccion.get('uniforme_contradictorio', False) or deteccion.get('ocluido', False) or
                      (track['id'] is not None and
                       (deteccion['equipo'] != track['equipo'] or not deteccion.get('equipo_fuerte', False))))
            if track['id'] is not None and not self.memoria_confiable(track, deteccion):
                dudosa = True
            if opuesto:
                track['contrarios'] = track.get('contrarios', 0) + 1
            elif deteccion.get('equipo_fuerte', False) and deteccion['equipo'] == track['equipo']:
                track['contrarios'] = 0
            if track['id'] is not None and dudosa:
                # Actualizar geometria sin contaminar la plantilla con una oclusion.
                for clave in ('vector', 'histograma', 'partes', 'reid'):
                    muestra[clave] = anterior.get(clave, {} if clave == 'partes' else None)
            track['historia'].append(muestra)
            track['aliases'][deteccion['raw_id']] = frame
            track['aliases'] = {raw: visto for raw, visto in track['aliases'].items()
                                if frame - visto <= self.memoria}
            if not dudosa and (not track['galeria'] or frame - track['galeria'][-1]['frame'] >= 5):
                track['galeria'].append(muestra)
            numero = deteccion.get('dorsal')
            if numero is not None and (track.get('dorsal_fijo') is None or track['dorsal_fijo'] == numero):
                track['dorsales'].append(numero)
                consenso = numero if deteccion.get('dorsal_verificado', False) else self.dorsal_confirmado(track)
                if consenso is not None and track.get('dorsal_fijo') is None:
                    propietario = self.propietario_dorsal(track['equipo'], consenso)
                    if propietario is None or propietario is track:
                        track['dorsal_fijo'] = consenso
            # Ventana en frames reales, no las ultimas diez apariciones dispersas.
            while track['historia'] and track['historia'][0]['frame'] <= frame - self.ventana:
                track['historia'].popleft()
            if track['id'] is not None and track['equipo'] is None:
                equipo_observado = deteccion['equipo']
                if equipo_observado in (0, 1) and sum(
                    m['equipo'] == equipo_observado and m.get('equipo_fuerte', False)
                    for m in track['historia']
                ) >= 3:
                    track['equipo'] = equipo_observado
            if track['id'] is None and len(track['historia']) >= 3:
                votos = [sum(m['equipo'] == equipo for m in track['historia'])
                         for equipo in range(3)]
                equipo = int(np.argmax(votos))
                if votos[equipo] >= 3:
                    competidores = [
                        rival for indice, rival in candidatos.items() if indice != i
                        and rival['historia'][-1]['equipo'] == equipo
                        and sum(m['equipo'] == equipo for m in rival['historia']) >= 2
                    ]
                    recuperado = self.recuperar(track, equipo, frame, competidores)
                    if dorsal_ambiguo and recuperado is self.tracks[elegido_dorsal]:
                        recuperado = None
                    if recuperado is not None:
                        recuperado['historia'] = deque(track['historia'], maxlen=self.ventana)
                        recuperado['galeria'].extend(m for m in track['galeria']
                                                     if self.memoria_confiable(recuperado, m))
                        recuperado['dorsales'].extend(track['dorsales'])
                        if recuperado.get('dorsal_fijo') is None and track.get('dorsal_fijo') is not None:
                            recuperado['dorsal_fijo'] = track['dorsal_fijo']
                        recuperado['aliases'] = dict(track['aliases'])
                        recuperado['espacio_valido'] = True
                        recuperado['asignado_frame'] = frame
                        track['fusionado'] = True
                        track = recuperado
                        self.recuperaciones += 1
                    cupos = (range(1, 6), range(6, 11), range(11, 13))
                    usados = {t['id'] for t in self.tracks if t['id'] is not None}
                    libre = next((k for k in cupos[equipo] if k not in usados), None)
                    esperando_reid = any(t['id'] is not None and t['equipo'] == equipo
                                         and not t.get('espacio_valido', True) for t in self.tracks)
                    if self.conservador and track['id'] is None:
                        if libre is None and equipo in (0, 1):
                            libre = max(usados | {12}) + 1
                        # Si el candidato podria ser una identidad ausente, esperar
                        # mas evidencia en vez de emitir una segunda identidad.
                        esperando_reid = any(
                            t['id'] is not None and t.get('asignado_frame') != frame
                            and (self.recuperacion_cercana(t, deteccion, frame)
                                 or self.reaparicion_prioritaria(t, track, equipo, frame))
                            and self.costo_reidentificacion(t, track, equipo) < .26
                            for t in self.tracks)
                    if (track['id'] is None and libre is not None
                            and not esperando_reid
                            and self.propietario_dorsal(equipo, self.dorsal_confirmado(track)) is None
                            and len(track['historia']) == self.ventana and votos[equipo] >= 8):
                        track['id'], track['equipo'] = libre, equipo
            if track['id'] is not None:
                self.fijar_ancla(track)
                if (deteccion.get('dorsal_verificado', False) and numero == self.dorsal_confirmado(track)
                        and not deteccion.get('ocluido', False) and deteccion.get('reid') is not None):
                    vistas = track.setdefault('vistas_dorsal', deque(maxlen=3))
                    if all(float(v @ deteccion['reid']) < .995 for v in list(track.get('anclas', []))+list(vistas)):
                        vistas.append(deteccion['reid'].copy())
                # Agregar pocas vistas distintas solo con evidencia propia y sin rival similar.
                if (not dudosa and muestra.get('reid') is not None and len(track.get('anclas', [])) < 3
                        and self.memoria_confiable(track, muestra)
                        and all(float(v @ muestra['reid']) < .995 for v in track.get('anclas', []))):
                    track.setdefault('anclas', []).append(muestra['reid'].copy())
                if deteccion['raw_id'] >= 0:
                    self.propietarios_raw[deteccion['raw_id']] = track['id']
                visibles.append(dict(deteccion, jugador_id=track['id'],
                                     equipo=track['equipo'],
                                     dorsal=self.dorsal_confirmado(track)))
            elif (self.conservador or permitir_seleccion) and deteccion['equipo'] != 2:
                self.pendientes[(frame, i)] = track
        self.tracks = [t for t in self.tracks if not t.get('fusionado', False)]
        return visibles
