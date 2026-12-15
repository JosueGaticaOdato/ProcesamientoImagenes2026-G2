"""Mantiene el historial y asigna identidades logicas con SciPy."""
from collections import deque

import numpy as np
from scipy.optimize import linear_sum_assignment

from identidad.continuidad import ContinuidadPistas
from identidad.movimiento_pistas import MovimientoPistas
from identidad.dorsales import DorsalesPistas
from identidad.memoria import MemoriaIdentidad
from identidad.asociacion import AsociacionPistas
from identidad.reaparicion_individual import ReaparicionIndividual


class SeguimientoJugadores(ContinuidadPistas, MovimientoPistas, DorsalesPistas,
                           MemoriaIdentidad, AsociacionPistas):
    """Coordina la asignacion y conserva los IDs aunque se pierda su observacion."""

    def __init__(self, ventana=10, memoria=90, conservador=False, verificar_elegido=False,
                 proteger_individual=False, diagnostico_reaparicion=False):
        self.ventana = ventana
        self.memoria = memoria
        self.tracks = []
        self.recuperaciones = 0
        self.rechazos_piernas = set()
        self.propietarios_raw = {}
        self.pendientes = {}
        self.id_prioritario = None
        self.conservador = conservador
        self.verificar_elegido = verificar_elegido
        self.reaparicion = ReaparicionIndividual(diagnostico_reaparicion) if proteger_individual else None

    def elegido(self):
        if self.id_prioritario is None:
            return None
        return next((t for t in self.tracks if t['id'] == self.id_prioritario), None)

    def refrescar_reid_del_elegido(self, recortes, frame):
        objetivo = self.elegido() if self.reaparicion is not None else None
        return objetivo is not None and not any(
            self.reaparicion.continua(objetivo, r.raw_id, r.caja, r.solape, frame, self.iou)
            for r in recortes)

    def autoriza_elegido(self, track, deteccion):
        if self.reaparicion is None or self.id_prioritario is None or track['id'] != self.id_prioritario:
            return True
        return deteccion['raw_id'] == self.reaparicion.raw_autorizado

    def anotar_asociacion(self, track, deteccion, motivo):
        if self.reaparicion is not None and self.id_prioritario is not None and track['id'] == self.id_prioritario:
            self.reaparicion.anotar(deteccion['raw_id'], asociacion=motivo)
        return 1000.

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

    def anotar_costos(self, indices, disponibles, detecciones, costos, filtrados, limite):
        fila = next((k for k, i in enumerate(indices) if self.tracks[i]['id'] == self.id_prioritario), None)
        if fila is None:
            return
        for j, d in enumerate(disponibles):
            raw = detecciones[d]['raw_id']
            if raw != self.reaparicion.raw_autorizado or costos[fila, j] >= 1000.:
                continue
            motivo = ('costo_alto' if costos[fila, j] >= limite else
                      'asociacion_ambigua' if filtrados[fila, j] >= limite else 'costo_aceptado')
            self.reaparicion.anotar(raw, asociacion=motivo, costo=float(costos[fila, j]))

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

    def actualizar(self, detecciones, frame, permitir_seleccion=False):
        """Asocia primero las identidades confirmadas y después las pistas candidatas."""
        self.pendientes.clear()
        self.rechazos_piernas.clear()
        if self.conservador:
            detecciones = [d for d in detecciones
                           if not d.get('uniforme_contradictorio')
                           and (not d.get('ocluido') or
                                (self.id_prioritario is not None and d.get('solape', 1.) <= .28))]
        # Los IDs confirmados quedan reservados incluso cuando desaparecen.
        self.tracks = [t for t in self.tracks if t['id'] is not None or
                       frame - t['historia'][-1]['frame'] < self.ventana]
        if self.reaparicion is not None:
            self.reaparicion.evaluar(self, self.elegido(), detecciones, frame)
        pares = []
        detecciones_ambiguas = set()
        # Primero recuperar confirmados; los candidatos no les roban detecciones.
        disponibles = list(range(len(detecciones)))
        for confirmados in (True, False):
            indices = [i for i, t in enumerate(self.tracks)
                       if (t['id'] is not None) == confirmados]
            if not indices or not disponibles:
                continue
            calcular_costo = self.costo_conservador if self.conservador else self.costo
            costos = np.array([[calcular_costo(self.tracks[i], detecciones[j], frame)
                                for j in disponibles] for i in indices])
            if confirmados and not self.conservador and self.id_prioritario is not None:
                for fila, i in enumerate(indices):
                    separada = self.separar_elegido_del_fondo(self.tracks[i], detecciones, frame)
                    if separada is not None and self.autoriza_elegido(self.tracks[i], separada):
                        columna = next(k for k, j in enumerate(disponibles) if detecciones[j] is separada)
                        costos[fila, columna] = -.20
            # Columnas ficticias permiten no asignar sin distorsionar otros pares.
            limite = .60 if self.conservador and confirmados else .85
            if confirmados:
                ambiguas_locales = self.columnas_con_identidad_ambigua(costos, limite=limite)
                detecciones_ambiguas.update(disponibles[j] for j in ambiguas_locales)
                filtrados = self.asociaciones_inequivocas(costos, limite=limite)
                if self.reaparicion is not None and self.reaparicion.traza is not None:
                    self.anotar_costos(indices, disponibles, detecciones, costos, filtrados, limite)
                costos = filtrados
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
        candidatos = (self.candidatos_actuales(pares, detecciones, frame)
                      if self.conservador or self.id_prioritario is not None else {})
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
            parcial = (self.reaparicion is not None and self.reaparicion.continuidad_parcial
                       and track['id'] is not None and track['id'] == self.id_prioritario)
            if parcial:
                dudosa = True
                muestra.update(ocluido=True, continuidad_parcial=True)
            if track['id'] is not None and not self.memoria_confiable(track, deteccion):
                dudosa = True
            if opuesto:
                track['contrarios'] = track.get('contrarios', 0) + 1
            elif deteccion.get('equipo_fuerte', False) and deteccion['equipo'] == track['equipo']:
                track['contrarios'] = 0
            if track['id'] is not None and dudosa:
                # Actualizar geometria sin contaminar la plantilla con una oclusion.
                for clave in ('vector', 'histograma', 'paleta_camiseta', 'partes', 'reid'):
                    muestra[clave] = anterior.get(clave, {} if clave == 'partes' else None)
                muestra['perfil_piernas'] = None
                muestra['color_zapatillas'] = None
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
                                     ocluido=deteccion.get('ocluido', False) or parcial,
                                     equipo=track['equipo'],
                                     dorsal=self.dorsal_confirmado(track)))
            elif (self.conservador or permitir_seleccion) and deteccion['equipo'] != 2:
                self.pendientes[(frame, i)] = track
        self.tracks = [t for t in self.tracks if not t.get('fusionado', False)]
        return visibles
