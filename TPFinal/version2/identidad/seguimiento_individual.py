"""Asocia detecciones con el jugador seleccionado y reserva su identidad."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from identidad.apariencia_individual import VistaApariencia, comparar
from identidad.confianza_temporal import ConfianzaTemporal, SEGUNDOS_PREDICCION
from identidad.seguimiento_jugadores import SeguimientoJugadores
from identidad.movimiento_individual import KalmanJugador
from identidad.reentrada import Reentrada
from video.movimiento_camara import trasladar_caja


SEGUNDOS_CRUCE = 1.5
SOLAPE_LIMPIO = .12
SOLAPE_PARCIAL = .35
SEGUNDOS_RETORNO_MISMO_ID = .30
PESO_LAB = np.array([.55, 1., 1.], dtype=np.float32)
ESTADOS = {
    'seleccion': 'Sin identificar',
    'visible': 'Jugador visible',
    'solape': 'Solape parcial',
    'cruce': 'Verificando trayectoria en el cruce',
    'buscando': 'Buscando al jugador',
    'confirmando': 'Confirmando reaparicion',
    'dorsal_ambiguo': 'Dorsal ambiguo',
    'apariencia_ambigua': 'Buscando al jugador',
    'fuera_de_camara': 'Fuera de camara (probable)',
    'corte': 'Buscando tras el corte',
}


@dataclass
class Candidato:
    raw: int
    frame: int
    caja: np.ndarray
    muestras: deque = field(default_factory=lambda: deque(maxlen=7))
    votos_borde: deque = field(default_factory=lambda: deque(maxlen=2))

    @property
    def puntaje(self):
        return float(np.median([m[1] for m in self.muestras]))

    @property
    def votos(self):
        return sum(int(m[2]) for m in self.muestras)


class SeguimientoIndividual:
    """Mantiene una sola identidad a través de pérdidas, cortes y nuevos IDs locales."""

    def __init__(self, fps, reid_activo, cruces_largos=False):
        self.fps = fps
        self.confianza = ConfianzaTemporal()
        self.reentrada = Reentrada(fps)
        self.kalman = KalmanJugador(fps)
        self.punto_cancha = None
        self.limite_cruce = max(4, round(SEGUNDOS_CRUCE * fps))
        self.evidencia = {}
        self.ventana_espacial = False
        self.reid_activo = reid_activo
        self.cruces_largos = cruces_largos
        self.id = None
        self.equipo = None
        self.color_uniforme = None
        self.dorsal = None
        self.dorsal_inicial = None
        self.pista_inicial = None
        self.ancla = None
        self.galeria = deque(maxlen=3)
        self.movimiento = deque(maxlen=5)
        self.candidato = None
        self.hipotesis = {}
        self.otros = {}
        self.margen = None
        self.ultimo_frame = -1
        self.ultimo_raw = None
        self.ultimo_centro_imagen = None
        self.hacia_fuera = False
        self.salida_probable = False
        self.racha_limpia = 0
        self.ultima_muestra = -1
        self.recuperaciones = 0
        self.estado = 'seleccion'
        self.fuente = None

    def seleccionar(self, jugador, deteccion, frame, dimensiones):
        """El clic fija el ID lógico y la primera referencia del jugador."""
        self.reentrada = Reentrada(self.fps)
        self.id = jugador['jugador_id']
        self.punto_cancha = None
        self.equipo = jugador['equipo'] if jugador['equipo'] in (0, 1) else None
        self.color_uniforme = deteccion.get('color_uniforme') if self.limpia(deteccion) else None
        self.dorsal = deteccion.get('dorsal') if deteccion.get('dorsal_verificado') else None
        self.pista_inicial = deteccion['raw_id']
        self.dorsal_inicial = deteccion.get('dorsal_lectura') if self.limpia(deteccion) else None
        self.ancla = None
        self.hipotesis.clear()
        self.otros.clear()
        self.galeria.clear()
        self.movimiento.clear()
        self.candidato = None
        self.ultimo_centro_imagen = None
        self.racha_limpia = 0
        self.ultima_muestra = frame
        self.salida_probable = False
        if self.limpia(deteccion):
            self.ancla = VistaApariencia.desde_deteccion(deteccion, frame)
        return self.aceptar(deteccion, frame, dimensiones, 'clic')

    def preparar_cuadro(self, matriz, corte):
        """Lleva el historial al encuadre actual. Un corte invalida la geometría."""
        self.margen = None
        self.evidencia.clear()
        if corte:
            self.confianza.reiniciar(0)
            self.punto_cancha = None
            self.reentrada = Reentrada(self.fps)
            self.kalman = KalmanJugador(self.fps)
            self.hipotesis.clear()
            self.otros.clear()
            self.movimiento.clear()
            self.candidato = None
            self.ultimo_centro_imagen = None
            self.hacia_fuera = self.salida_probable = False
            self.racha_limpia = 0
            self.estado = 'corte'
            return
        self.kalman.predecir(matriz, perdido=self.fuente is None)
        if matriz is not None:
            self.movimiento = deque(((i, trasladar_caja(c, matriz)) for i, c in self.movimiento), maxlen=5)
            for pista in self.hipotesis.values():
                pista.caja = trasladar_caja(pista.caja, matriz)
            self.otros = {raw: (i, trasladar_caja(caja, matriz)) for raw, (i, caja) in self.otros.items()}

    def coincide_local(self, raw, caja, frame):
        return (raw >= 0 and raw == self.ultimo_raw and frame == self.ultimo_frame + 1
                and bool(self.movimiento) and SeguimientoJugadores.iou(caja, self.movimiento[-1][1]) >= .25)

    def prioridad_ocr(self, deteccion, frame):
        if not self.equipo_compatible(deteccion):
            return -1, 0.
        if (deteccion['raw_id'] == self.ultimo_raw and self.movimiento
                and frame - self.ultimo_frame <= self.limite_cruce and not self.salida_probable):
            return 4, 0.
        if self.candidato is not None and deteccion['raw_id'] == self.candidato.raw:
            return 3, 0.
        if self.movimiento and not self.salida_probable and frame - self.ultimo_frame <= self.limite_cruce:
            distancia = self.kalman.distancia(deteccion['box'])
            if distancia < 1.:
                return 2, -distancia
        return 0, 0.

    def buscar_reid(self, recortes, frame):
        """Refresca durante el cruce y alterna después de la ventana espacial."""
        if self.id is None:
            return False
        continua = any(self.coincide_local(r[1], r[0], frame) and r[7] <= SOLAPE_LIMPIO
                       and r[8] <= .30 for r in recortes)
        return self.estado == 'solape' or (continua and self.confianza.valor < 20) or (not continua and (
            frame % 2 == 0 or frame - self.ultimo_frame <= self.limite_cruce))

    @staticmethod
    def limpia(deteccion):
        return (not deteccion.get('ocluido') and deteccion['solape'] <= SOLAPE_LIMPIO
                and deteccion.get('contencion', 0.) <= .30)

    def distancia_uniforme(self, deteccion):
        actual = deteccion.get('color_uniforme')
        if self.color_uniforme is None or actual is None:
            return None
        return float(np.linalg.norm((self.color_uniforme - actual) * PESO_LAB))

    def equipo_compatible(self, deteccion):
        observado = deteccion['equipo']
        if (observado == 2 or deteccion.get('uniforme_contradictorio')
                or (self.equipo is not None and observado not in (None, self.equipo))):
            return False
        if self.equipo is not None and observado == self.equipo:
            return True
        distancia = self.distancia_uniforme(deteccion)
        return distancia is None or distancia <= 38.

    def uniforme_confirmado(self, deteccion):
        if self.equipo is not None and deteccion['equipo'] == self.equipo:
            return True
        distancia = self.distancia_uniforme(deteccion)
        return distancia is not None and distancia <= 23.

    def dorsal_contradictorio(self, deteccion):
        # Una lectura inicial aislada nunca identifica al jugador por sí sola.
        # Sirve de advertencia si otra pista repite un número distinto.
        repetido = deteccion.get('dorsal_repetido')
        if self.dorsal is None:
            return (self.dorsal_inicial is not None and deteccion['raw_id'] != self.pista_inicial
                    and repetido is not None and repetido != self.dorsal_inicial)
        numero = deteccion.get('dorsal_lectura')
        if numero is None and deteccion.get('dorsal_verificado'):
            numero = deteccion.get('dorsal')
        if numero is None:
            numero = repetido
        return numero is not None and numero != self.dorsal

    def actualizar(self, detecciones, frame, dimensiones):
        """Devuelve la caja aceptada o deja el ID reservado para la reaparición."""
        self.reentrada.actualizar(detecciones, frame, dimensiones, self.ultimo_frame)
        # Un solape breve conserva el último lugar fiable de cada compañero.
        self.otros = {raw: (i, caja) for raw, (i, caja) in self.otros.items()
                      if frame - i <= self.limite_cruce}
        for d in detecciones:
            raw = d['raw_id']
            if raw not in self.otros or not self.limpia(d):
                continue
            i, anterior = self.otros[raw]
            altura = max(1., anterior[3] - anterior[1])
            salto = np.linalg.norm(SeguimientoJugadores.centro(d['box']) - SeguimientoJugadores.centro(anterior))
            # BoT-SORT puede reutilizar un ID ajeno tras varios cuadros ausente.
            # Liberarlo para competir sólo si reaparece sobre la trayectoria
            # elegida y claramente lejos de su propia última posición.
            # Al cambiar el ID sin interrupción, la caja puede conservar casi
            # toda su superficie aunque la cámara haya acercado ambas pistas.
            misma_caja = (self.movimiento and frame == self.ultimo_frame + 1
                          and SeguimientoJugadores.iou(d['box'], self.movimiento[-1][1]) >= .60)
            reasignado = (frame - i > 2 and self.movimiento and frame - self.ultimo_frame <= self.limite_cruce
                          and not (self.salida_probable or self.hacia_fuera)
                          and (misma_caja or salto > .45 * altura) and self.kalman.distancia(d['box']) < .25)
            if not reasignado and salto <= altura * (.30 + 1.2 * (frame - i) / self.fps):
                self.otros[raw] = (frame, d['box'].copy())
            else:
                del self.otros[raw]  # Posible reutilización del ID local.
        # El plazo del recuadro estimado es sólo visual. Las hipótesis
        # sobreviven hasta que vence la ventana espacial o se detecta un corte.
        observado = self.asociar(detecciones, frame, dimensiones)
        if observado is None:
            self.confianza.ausencia(frame - self.ultimo_frame, self.limite_cruce,
                                    self.salida_probable or not self.movimiento or self.estado == 'dorsal_ambiguo')
        if observado is not None:
            self.otros.pop(self.ultimo_raw, None)
            if self.limpia(observado):
                self.otros.update({d['raw_id']: (frame, d['box'].copy()) for d in detecciones
                                   if d['raw_id'] >= 0 and d['raw_id'] != self.ultimo_raw and self.limpia(d)})
        return observado

    def caja_estimada(self, frame, dimensiones):
        """Predicción exclusivamente gráfica. Nunca corrige Kalman ni alimenta la trayectoria."""
        gap = frame - self.ultimo_frame
        if (not self.movimiento or self.confianza.valor < 20 or self.salida_probable
                or self.hacia_fuera or not 0 < gap <= SEGUNDOS_PREDICCION * self.fps):
            return None
        alto, ancho = dimensiones
        centro = self.kalman.estado[:2]
        if not (0 <= centro[0] < ancho and 0 <= centro[1] < alto):
            return None
        cajas = [c for _, c in self.movimiento]
        mitad = np.median([c[2:] - c[:2] for c in cajas], axis=0) / 2
        return np.r_[centro - mitad, centro + mitad]

    def asociar(self, detecciones, frame, dimensiones):
        gap = frame - self.ultimo_frame
        filtrar_salto = (bool(self.movimiento) and 0 < gap <= self.limite_cruce
                         and not (self.hacia_fuera or self.salida_probable))
        aptas = []
        continuables = []
        original = None
        for d in detecciones:
            raw = d['raw_id']
            conflicto = self.dorsal_contradictorio(d)
            if conflicto:
                self.evidencia.setdefault('descartados', []).append(str(raw))
                if raw == self.ultimo_raw and self.confianza.valor >= 20:
                    self.confianza.reiniciar(0)
                    self.hipotesis.clear()
            if d['confianza'] < .15 or raw < 0:
                continue
            # Una camiseta contaminada no debe borrar la posición de la pista.
            # Una duda de color sólo admite continuidad del mismo ID.
            if raw == self.ultimo_raw and not conflicto:
                original = d
                # Sólo una clasificación incierta admite tolerancia. Los rivales
                # claramente clasificados siguen excluidos del seguimiento.
                rival = (d['equipo'] == 2 or (self.equipo is not None and
                         d['equipo'] not in (self.equipo, None) and d.get('equipo_fuerte')))
                if not rival and (self.equipo_compatible(d) or gap == 1):
                    continuables.append(d)
            if d['confianza'] < .20:
                continue
            if conflicto or not self.equipo_compatible(d):
                self.hipotesis.pop(raw, None)
                continue
            if filtrar_salto and raw != self.ultimo_raw:
                motivo = self.kalman.evaluar_salto(self.movimiento[-1][1], d['box'], gap / self.fps,
                                                   self.punto_cancha, d.get('punto_cancha'))
                if motivo:
                    self.descartar(raw, motivo)
                    continue
            aptas.append(d)
        mismo_equipo = [d for d in aptas if d['confianza'] >= .40 and self.uniforme_confirmado(d)]
        dorsales = [d for d in mismo_equipo if self.dorsal is not None and d.get('dorsal_verificado')
                    and d.get('dorsal') == self.dorsal and d.get('dorsal_lectura') == self.dorsal and self.limpia(d)]
        if len(dorsales) == 1:
            return self.aceptar(dorsales[0], frame, dimensiones, 'dorsal')
        if len(dorsales) > 1:
            self.candidato = None
            return self.pausar(dimensiones, 'dorsal_ambiguo')

        continua = self.continuar(continuables, detecciones, frame)
        if continua is not None:
            fuente = 'continuidad'
            if not self.limpia(continua):
                fuente = 'continuidad_parcial'
            elif self.estado == 'solape' or frame > self.ultimo_frame + 1:
                fuente = 'continuidad_tras_cruce'
            return self.aceptar(continua, frame, dimensiones, fuente)
        base = aptas if self.ancla is None else mismo_equipo
        libres = [d for d in base if d['raw_id'] not in self.otros]
        return self.reaparecer(libres, frame, dimensiones, original)

    def descartar(self, raw, motivo):
        self.hipotesis.pop(raw, None)
        self.evidencia.setdefault('rechazos', []).append(f'{raw}={motivo}')

    def continuar(self, aptas, detecciones, frame):
        """Mantiene exclusivamente la pista local previa si su movimiento sigue siendo claro."""
        gap = frame - self.ultimo_frame
        if self.confianza.valor < 20 or not self.movimiento or not 1 <= gap <= max(1, round(SEGUNDOS_RETORNO_MISMO_ID * self.fps)):
            return None
        if gap > 1 and (self.hacia_fuera or self.salida_probable or self.ancla is None):
            return None
        ultima = self.movimiento[-1][1]
        for d in aptas:
            if d['raw_id'] != self.ultimo_raw:
                continue
            limpia = self.limpia(d)
            cruce = not limpia or self.estado == 'solape' or gap > 1
            propia = SeguimientoJugadores.iou(ultima, d['box'])
            anterior = np.prod(ultima[2:] - ultima[:2])
            actual = np.prod(d['box'][2:] - d['box'][:2])
            proporcion = actual / max(1., anterior)
            if not cruce and (propia < .25 or not .60 <= proporcion <= 1.65):
                continue
            geometria_fuerte = False
            if cruce:
                error = self.kalman.distancia(d['box'])
                self.evidencia.update(original=self.ultimo_raw, error_original=error, original_limpia=limpia)
                if not .45 <= proporcion <= 1.90 or error > .22 + .35 * gap / self.fps:
                    continue
                # Tras varios cuadros sin caja se compara contra el centro
                # predicho, ya que el jugador pudo abandonar la caja anterior.
                rivales = [r for r in detecciones if r is not d and r['confianza'] >= .20]
                if limpia:
                    if gap == 1 and propia < .20:
                        continue
                    if any(self.kalman.distancia(r['box']) < error + .10 for r in rivales):
                        continue
                else:
                    if gap > 1 or d['solape'] > SOLAPE_PARCIAL or d.get('contencion', 0.) > .60:
                        continue
                    rival = max((SeguimientoJugadores.iou(ultima, r['box']) for r in rivales), default=0.)
                    if propia < .45 or propia - rival < .15:
                        continue
                    geometria_fuerte = propia >= .58 and propia - rival >= .20 and error <= .16
                    if self.ancla is None and not geometria_fuerte:
                        continue
            uniforme_dudoso = not self.equipo_compatible(d)
            debil = d['confianza'] < .40
            if (debil or uniforme_dudoso or self.confianza.valor < 50) and (
                    self.kalman.distancia(d['box']) > .22 or (gap == 1 and propia < .45)):
                continue
            comparacion = None
            if self.ancla is not None:
                comparacion = comparar(self.ancla, VistaApariencia.desde_deteccion(d, frame))
                # Un recorte mezclado no es una referencia fiable. Si falta
                # pose, aceptar sólo una continuidad geométrica muy clara.
                if not limpia and not comparacion.partes_pose:
                    if not geometria_fuerte:
                        continue
                elif gap > 1 and (comparacion.apariencia < .64
                                  or (comparacion.reid is not None and comparacion.reid < .62)):
                    continue
                elif not limpia and comparacion.apariencia < .45:
                    continue
                self.evidencia.update(apariencia=comparacion.apariencia, osnet=comparacion.reid)
            if not self.confianza.observar(comparacion, limpia, uniforme_dudoso, debil):
                self.hipotesis.clear()
                return None
            return d
        return None

    def reaparecer(self, candidatos, frame, dimensiones, original=None):
        gap = frame - self.ultimo_frame
        limite = self.limite_cruce
        cerca = bool(self.movimiento) and not (self.salida_probable or self.hacia_fuera) and gap <= limite
        if not cerca and self.ventana_espacial:
            self.hipotesis.clear()
        self.ventana_espacial = cerca
        self.candidato = None
        if self.ancla is None:
            if self.confianza.valor < 20 or not cerca or gap > max(4, round(.55 * self.fps)):
                return self.pausar(dimensiones)
            vecinas = [d for d in candidatos if self.kalman.distancia(d['box']) < .4]
            if (len(vecinas) == 1 and vecinas[0]['raw_id'] == self.ultimo_raw
                    and self.limpia(vecinas[0]) and vecinas[0]['confianza'] >= .45):
                return self.aceptar(vecinas[0], frame, dimensiones, 'pista_inicial')
            return self.pausar(dimensiones)
        ventana = max(6, round(.45 * self.fps))
        radio = .55 + .55 * gap / self.fps
        # La caja original puede estar parcialmente cubierta por un tercero.
        # Conservarla como referencia geométrica sin aprender del recorte mezclado.
        proteger = False
        if cerca and original is not None:
            error = self.kalman.distancia(original['box'])
            escala = (original['box'][3] - original['box'][1]) / self.kalman.altura
            proteger = error <= min(.85, radio) and .5 <= escala <= 1.7
            self.evidencia.update(original=self.ultimo_raw, error_original=error,
                                  original_limpia=self.limpia(original), protegida=proteger)
            utilizable = self.limpia(original) and self.equipo_compatible(original)
            if proteger and not utilizable and gap <= max(4, round(.6 * self.fps)):
                self.hipotesis.clear()
                self.candidato = None
                return self.pausar(dimensiones, 'cruce')
            if proteger and utilizable and original['confianza'] >= .40:
                if all(d['raw_id'] != self.ultimo_raw for d in candidatos):
                    candidatos.append(original)
        self.hipotesis = {raw: p for raw, p in self.hipotesis.items() if frame - p.frame <= ventana}
        actuales = {}
        extendida = (self.cruces_largos and bool(self.movimiento) and gap <= 3 * self.fps
                     and not (self.salida_probable or self.hacia_fuera))
        referencias = (self.ancla, *self.galeria)
        usar_osnet = self.reid_activo and any(v.reid is not None for v in referencias)
        for d in candidatos:
            if not self.limpia(d):
                continue
            distancia = self.kalman.distancia(d['box']) if cerca else None
            if cerca and distancia > 1.6 * radio:
                continue
            actual = VistaApariencia.desde_deteccion(d, frame)
            comparaciones = [comparar(vista, actual) for vista in referencias]
            profundas = [c for c in comparaciones if c.reid is not None]
            raw = d['raw_id']
            cambio = raw != self.ultimo_raw
            if usar_osnet and not profundas and (not cerca or cambio or self.confianza.valor < 20):
                # Esperar la próxima extracción sin repetir votos de la caché.
                continue
            disponibles = profundas or comparaciones
            con_pose = [c for c in disponibles if c.partes_pose]
            mejor = max(con_pose or disponibles, key=lambda c: c.puntaje)
            ancla = comparaciones[0]
            if cerca and cambio:
                # Si la pista original sigue siendo plausible, exigir más
                # evidencia visual para transferir la identidad.
                minimo_osnet = .82 if proteger else .62
                minimo_visual = .70 if proteger else .64
                if mejor.reid is not None and mejor.reid < minimo_osnet:
                    self.descartar(raw, 'osnet')
                    continue
                if mejor.apariencia < (minimo_visual if mejor.reid is not None else .76):
                    self.descartar(raw, 'apariencia')
                    continue
                if mejor.reid is None and mejor.regiones < 2:
                    self.descartar(raw, 'regiones')
                    continue
            pista = self.hipotesis.get(raw)
            if (pista is None or frame - pista.frame > max(3, round(.25 * self.fps))
                    or SeguimientoJugadores.iou(pista.caja, d['box']) < .20):
                pista = self.hipotesis[raw] = Candidato(raw, frame, d['box'].copy())
            pista.frame, pista.caja = frame, d['box'].copy()
            while pista.muestras and frame - pista.muestras[0][0] > ventana:
                pista.muestras.popleft()

            if cerca:
                # El centro previsto domina durante un cruce. OSNet sólo aporta
                # una fracción del puntaje y puede faltar en recortes pequeños.
                posicion = np.exp(-.5 * (distancia / radio) ** 2)
                visual = mejor.apariencia if mejor.reid is None else .55 * mejor.apariencia + .45 * mejor.reid
                puntaje = .62 * posicion + .38 * visual
                escala = (d['box'][3] - d['box'][1]) / self.kalman.altura
                voto = (distancia <= radio and .55 <= escala <= 1.65
                        and mejor.apariencia >= .54 and d['confianza'] >= .40)
                if not cambio and self.confianza.valor < 20:
                    # Tras una contradicción persistente exigir que se revierta
                    # antes de rehabilitar el ID, sin tratarlo como un extraño.
                    voto = (voto and distancia <= .5 * radio and mejor.apariencia >= .64
                            and (mejor.reid is None or mejor.reid >= .55))
            else:
                puntaje = mejor.puntaje
                if mejor.reid is None:
                    voto = mejor.regiones >= 3 and ancla.apariencia >= .80 and mejor.apariencia >= .93
                else:
                    voto = (mejor.reid >= (.82 if extendida else .84) and mejor.apariencia >= .70
                            and (ancla.reid is None or ancla.reid >= .70))
                if mejor.detalle_inferior is not None and mejor.detalle_inferior < .60:
                    voto = False
            pista.muestras.append((frame, puntaje, voto))
            actuales[raw] = (d, mejor, distancia)

        # Un rival que acaba de quedar tapado aún cuenta para el margen, pero
        # sólo una observación nueva puede confirmar la recuperación.
        vecinas = [raw for raw, (_, _, error) in actuales.items() if cerca and error <= radio]
        disputa = proteger or len(vecinas) > 1

        def puntaje_ajustado(pista):
            penalizacion = .10 if disputa and pista.raw != self.ultimo_raw else 0.
            return pista.puntaje - penalizacion

        ranking = sorted((p for p in self.hipotesis.values() if frame - p.frame <= 2),
                         key=puntaje_ajustado, reverse=True)
        if not ranking:
            return self.pausar(dimensiones)
        self.candidato = lider = ranking[0]
        if lider.raw not in actuales:
            return self.pausar(dimensiones, 'confirmando')
        d, mejor, distancia = actuales[lider.raw]
        self.evidencia.update(raw=lider.raw, distancia=distancia, apariencia=mejor.apariencia,
                              osnet=mejor.reid, voto=lider.muestras[-1][2], votos=lider.votos,
                              partes_pose=mejor.partes_pose)
        margen_minimo = .055 if cerca else .045 if mejor.reid is not None else .06
        transferencia = disputa and lider.raw != self.ultimo_raw
        if transferencia:
            margen_minimo = .075
        if proteger and transferencia and self.ultimo_raw not in actuales:
            # Mientras la pista siga cerca y tapada, evitar transferir por descarte.
            return self.pausar(dimensiones, 'cruce')
        if len(ranking) > 1:
            self.margen = puntaje_ajustado(lider) - puntaje_ajustado(ranking[1])
            self.evidencia.update(segundo=ranking[1].raw)
            if self.margen < margen_minimo:
                return self.pausar(dimensiones, 'apariencia_ambigua')
        # Dos lecturas independientes pueden confirmar una entrada por el
        # mismo borde. Ambas deben ganar frente a los demás con margen amplio.
        if (self.salida_probable and lider.raw in self.reentrada.entradas
                and lider.muestras[-1][2] and mejor.reid is not None and mejor.reid >= .86
                and mejor.apariencia >= .75 and d['confianza'] >= .60
                and (self.margen is None or self.margen >= .06)):
            if lider.votos_borde and frame - lider.votos_borde[-1] > max(3, round(.20 * self.fps)):
                lider.votos_borde.clear()
            lider.votos_borde.append(frame)
            hacia_dentro = self.reentrada.hacia_dentro(d, dimensiones)
            self.evidencia.update(votos_borde=len(lider.votos_borde), hacia_dentro=hacia_dentro)
            if len(lider.votos_borde) == 2 and hacia_dentro:
                return self.aceptar(d, frame, dimensiones, 'reentrada')
        ventaja_clara = self.margen is not None and self.margen >= .075
        if cerca:
            requeridos = 3 if transferencia or self.confianza.valor < 20 else 2
        else:
            requeridos = 3 if ventaja_clara and mejor.reid is not None else 4
        self.evidencia['requeridos'] = requeridos
        if (lider.muestras[-1][2] and lider.votos >= requeridos
                and lider.votos * 3 >= len(lider.muestras) * 2):
            return self.aceptar(d, frame, dimensiones, 'kalman' if cerca else 'apariencia')
        return self.pausar(dimensiones, 'confirmando' if lider.votos else 'buscando')

    def pausar(self, dimensiones, motivo='buscando'):
        self.racha_limpia = 0
        if self.movimiento:
            x1, y1, x2, y2 = self.movimiento[-1][1]
            alto, ancho = dimensiones
            self.salida_probable |= self.hacia_fuera or x2 < 0 or x1 >= ancho or y2 < 0 or y1 >= alto
        if self.estado != 'corte' or motivo != 'buscando':
            self.estado = 'fuera_de_camara' if self.salida_probable and motivo == 'buscando' else motivo
        self.fuente = None
        return None

    def aceptar(self, deteccion, frame, dimensiones, fuente):
        if not fuente.startswith('continuidad'):
            self.confianza.reiniciar(100 if fuente in ('clic', 'dorsal') else 80)
            self.confianza.aprender = fuente == 'clic'
        reconectado = fuente != 'clic' and (self.ultimo_frame != frame - 1 or not self.movimiento
                                           or self.ultimo_raw != deteccion['raw_id'])
        if reconectado:
            self.recuperaciones += 1
            self.movimiento.clear()
            self.ultimo_centro_imagen = None
            self.racha_limpia = 0
        self.candidato = None
        self.hipotesis.clear()
        self.salida_probable = False
        limpia = self.limpia(deteccion)
        self.evidencia['regiones_pose'] = ','.join(deteccion.get('pose', {}))
        if (limpia and self.confianza.aprender and self.dorsal is None and deteccion['raw_id'] == self.pista_inicial
                and self.recuperaciones == 0 and deteccion.get('dorsal_lectura') is not None):
            if self.dorsal_inicial is None or deteccion.get('dorsal_repetido') is not None:
                self.dorsal_inicial = deteccion['dorsal_lectura']
        self.racha_limpia = self.racha_limpia + 1 if limpia and self.confianza.aprender else 0
        self.estado = 'visible' if limpia else 'solape'
        self.fuente = fuente
        caja = deteccion['box'].copy()
        conservar_prediccion = fuente in ('kalman', 'continuidad_tras_cruce')
        self.kalman.observar(caja, parcial=not limpia,
                             reiniciar=fuente == 'clic' or (reconectado and not conservar_prediccion))
        self.movimiento.append((frame, caja))
        self.ultimo_frame, self.ultimo_raw = frame, deteccion['raw_id']
        self.registrar_borde(caja, dimensiones)
        if limpia and self.confianza.aprender and (not reconectado or self.ancla is None):
            self.actualizar_referencias(deteccion, frame)
        return dict(deteccion, jugador_id=self.id, equipo=self.equipo, dorsal=self.dorsal, ocluido=not limpia)

    def registrar_borde(self, caja, dimensiones):
        centro = SeguimientoJugadores.centro(caja)
        anterior = self.ultimo_centro_imagen
        self.ultimo_centro_imagen = centro
        self.hacia_fuera = False
        self.reentrada.borde = None
        self.reentrada.entradas.clear()
        if anterior is not None:
            dx, dy = centro - anterior
            self.reentrada.registrar_salida(caja, dimensiones, dx, dy)
            self.hacia_fuera = self.reentrada.borde is not None

    def actualizar_referencias(self, deteccion, frame):
        if deteccion['confianza'] < .45:
            return
        if self.ancla is not None and self.racha_limpia < max(4, round(.25 * self.fps)):
            return
        vista = VistaApariencia.desde_deteccion(deteccion, frame)
        if self.ancla is None:
            self.ancla = vista
        comparacion = comparar(self.ancla, vista)
        if comparacion.apariencia < .74 or (comparacion.reid is not None and comparacion.reid < .81):
            return
        if self.equipo is None and deteccion['equipo_fuerte'] and deteccion['equipo'] in (0, 1):
            self.equipo = deteccion['equipo']
        if self.color_uniforme is None:
            self.color_uniforme = deteccion.get('color_uniforme')
        if self.dorsal is None and deteccion.get('dorsal_verificado'):
            self.dorsal = deteccion['dorsal']
        if frame - self.ultima_muestra < max(5, round(.65 * self.fps)):
            return
        if self.reid_activo and vista.reid is None:
            return
        comparables = (anterior for anterior in (self.ancla, *self.galeria)
                       if vista.reid is None or anterior.reid is not None)
        if any(comparar(anterior, vista).puntaje > .98 for anterior in comparables):
            return
        self.galeria.append(vista)
        self.ultima_muestra = frame
