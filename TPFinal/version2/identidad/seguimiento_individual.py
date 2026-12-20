"""Asocia detecciones con el jugador seleccionado y reserva su identidad."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from identidad.apariencia_individual import VistaApariencia, comparar
from identidad.confianza_temporal import ConfianzaTemporal, SEGUNDOS_PREDICCION
from equipos.verificacion_torso import VerificadorTorso
from identidad.seguimiento_jugadores import SeguimientoJugadores
from identidad.movimiento_individual import KalmanJugador, rumbo_reciente
from identidad.memoria_companeros import MemoriaCompaneros
from identidad.vistas_recientes import VistasRecientes
from identidad.coexistencia import Coexistencia
from identidad.intercambio_pistas import IntercambioPistas
from identidad.reentrada import Reentrada
from video.movimiento_camara import trasladar_caja


SEGUNDOS_CRUCE = 1.5
SOLAPE_LIMPIO = .12
SOLAPE_PARCIAL = .35
SEGUNDOS_RETORNO_MISMO_ID = .30
SEGUNDOS_RESERVA_LIDER = .25
SEGUNDOS_ESTABILIZACION = .85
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
    vista: VistaApariencia | None = None
    numero: str | None = None
    inicio_id: int = -1
    ultimo_voto_giro: int = -1

    @property
    def votos_propios(self):
        """Los votos heredados ayudan al orden, pero no confirman solos otro ID."""
        return sum(int(voto) for frame, _, voto in self.muestras if frame >= self.inicio_id)

    @property
    def puntaje(self):
        return float(np.median([m[1] for m in self.muestras]))

    @property
    def votos(self):
        return sum(int(m[2]) for m in self.muestras)

    def envejecer(self, frame, reserva, ventana):
        """Tras la reserva, retira las muestras más antiguas de forma gradual."""
        ausencia = max(0, frame - self.frame - reserva)
        capacidad = self.muestras.maxlen
        conservar = capacidad - int(capacidad * ausencia / max(1, ventana - reserva))
        while self.muestras and (frame - self.muestras[0][0] > ventana or
                                 len(self.muestras) > conservar):
            self.muestras.popleft()

    def compatible(self, d, vista, frame, fps):
        """Admite un desplazamiento breve sólo con respaldo visual del mismo ID."""
        if SeguimientoJugadores.iou(self.caja, d['box']) >= .20:
            return True
        if self.vista is None or frame - self.frame <= 1:
            return False
        salto = np.linalg.norm(SeguimientoJugadores.centro(self.caja) -
                               SeguimientoJugadores.centro(d['box']))
        altura = max(1., self.caja[3] - self.caja[1])
        return (salto / altura <= .20 + 1.6 * (frame - self.frame) / fps
                and comparar(self.vista, vista).puntaje >= .80)


class SeguimientoIndividual:
    """Mantiene una sola identidad a través de pérdidas, cortes y nuevos IDs locales."""

    def __init__(self, fps, reid_activo, cruces_largos=False, *, centros=None, perfiles=None,
                 uniformes_azul_blanco=False):
        self.fps = fps
        self.torso = VerificadorTorso(centros, perfiles)
        self.uniformes_azul_blanco = uniformes_azul_blanco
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
        self.lecturas_propias = deque(maxlen=3)
        self.lecturas_estables = deque(maxlen=4)
        self.lecturas_retorno = {}
        self.dorsal_reserva = None
        self.ultimo_dorsal_fiable = None
        self.cruce_reciente = False
        self.ancla = None
        self.galeria = deque(maxlen=3)
        self.movimiento = deque(maxlen=5)
        self.movimiento_limpio = deque(maxlen=3)
        self.movimiento_pistas = {}
        self.candidato = None
        self.hipotesis = {}
        self.ids_visibles = set()
        self.otros = {}
        self.companeros = MemoriaCompaneros(fps)
        self.recientes = VistasRecientes(fps)
        self.provisionales = VistasRecientes(fps)
        self.coexistencia = Coexistencia(fps)
        self.intercambio = IntercambioPistas(fps)
        self.estabilizando = False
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
        self.intercambio = IntercambioPistas(self.fps)
        self.companeros.limpiar()
        self.recientes.limpiar()
        self.provisionales.limpiar()
        self.coexistencia = Coexistencia(self.fps)
        self.estabilizando = False
        self.recuperaciones = 0
        self.punto_cancha = None
        self.equipo = jugador['equipo'] if jugador['equipo'] in (0, 1) else None
        self.color_uniforme = deteccion.get('color_uniforme') if self.limpia(deteccion) else None
        self.dorsal = deteccion.get('dorsal') if deteccion.get('dorsal_verificado') else None
        self.lecturas_propias.clear()
        self.ultimo_dorsal_fiable = None
        self.lecturas_estables.clear()
        self.lecturas_retorno.clear()
        self.dorsal_reserva = None
        self.cruce_reciente = False
        self.torso.limpiar_pistas()
        self.torso.referencia = deteccion.get('perfil_torso') if self.limpia(deteccion) else None
        self.dorsal_inicial = self.dorsal
        self.ancla = None
        self.hipotesis.clear()
        self.otros.clear()
        self.galeria.clear()
        self.movimiento.clear()
        self.movimiento_limpio.clear()
        self.movimiento_pistas.clear()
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
            self.intercambio = IntercambioPistas(self.fps)
            self.companeros.limpiar()
            self.recientes.limpiar()
            self.provisionales.limpiar()
            self.coexistencia = Coexistencia(self.fps)
            self.cruce_reciente = False
            self.lecturas_propias.clear()
            self.ultimo_dorsal_fiable = None
            self.lecturas_estables.clear()
            self.lecturas_retorno.clear()
            self.dorsal_reserva = None
            self.torso.limpiar_pistas()
            self.confianza.reiniciar(0)
            self.punto_cancha = None
            self.reentrada = Reentrada(self.fps)
            self.kalman = KalmanJugador(self.fps)
            self.hipotesis.clear()
            self.otros.clear()
            self.movimiento.clear()
            self.movimiento_limpio.clear()
            self.movimiento_pistas.clear()
            self.candidato = None
            self.ultimo_centro_imagen = None
            self.hacia_fuera = self.salida_probable = False
            self.racha_limpia = 0
            self.estado = 'corte'
            return
        self.kalman.predecir(matriz, perdido=self.fuente is None)
        if matriz is not None:
            self.companeros.compensar(matriz)
            self.movimiento = deque(((i, trasladar_caja(c, matriz)) for i, c in self.movimiento), maxlen=5)
            self.movimiento_limpio = deque(
                ((i, trasladar_caja(c, matriz)) for i, c in self.movimiento_limpio), maxlen=3)
            for raw, muestras in self.movimiento_pistas.items():
                self.movimiento_pistas[raw] = deque(
                    ((i, trasladar_caja(caja, matriz)) for i, caja in muestras), maxlen=3)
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
        if self.estado == 'solape' or frame <= self.intercambio.hasta:
            return True
        if continua:
            return self.confianza.valor < 20
        return frame % 2 == 0 or frame - self.ultimo_frame <= self.limite_cruce

    @staticmethod
    def limpia(deteccion):
        return (not deteccion.get('ocluido') and deteccion['solape'] <= SOLAPE_LIMPIO
                and deteccion.get('contencion', 0.) <= .30)

    def distancia_uniforme(self, deteccion):
        actual = deteccion.get('color_uniforme')
        if self.color_uniforme is None or actual is None:
            return None
        perfil = self.torso.perfiles.get(self.equipo)
        pesos = (perfil.peso_luz, 1., 1.) if perfil is not None else PESO_LAB
        return float(np.linalg.norm((self.color_uniforme - actual) * pesos))

    def equipo_compatible(self, deteccion):
        if deteccion.get('arbitro') or deteccion.get('veredicto_torso') == 'rival':
            return False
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
        # Antes de confirmar el dorsal, sólo confrontar dos consensos recientes.
        repetido = deteccion.get('dorsal_repetido')
        if self.dorsal is None:
            return (self.dorsal_inicial is not None and deteccion['raw_id'] != self.ultimo_raw
                    and repetido is not None and repetido != self.dorsal_inicial)
        numero = deteccion.get('dorsal_lectura')
        if numero is None and deteccion.get('dorsal_verificado'):
            numero = deteccion.get('dorsal')
        if numero is None:
            numero = repetido
        return numero is not None and numero != self.dorsal

    def error_ocr_aislado(self, d, frame):
        """Tolera una sola lectura dudosa en la misma caja recién verificada."""
        return (self.ultimo_dorsal_fiable is not None
                and 0 < frame - self.ultimo_dorsal_fiable <= max(2, round(.20 * self.fps))
                and frame == self.ultimo_frame + 1 and d['raw_id'] == self.ultimo_raw
                and d.get('dorsal_lectura') is not None and not d.get('dorsal_verificado')
                and d.get('dorsal_repetido') is None and self.confianza.valor >= 80
                and self.estado == 'visible' and self.limpia(d) and d['confianza'] >= .55
                and self.equipo_compatible(d) and self.uniforme_confirmado(d)
                and bool(self.movimiento)
                and SeguimientoJugadores.iou(self.movimiento[-1][1], d['box']) >= .70)

    def aprender_dorsal(self, d, frame):
        """Acumula OCR del jugador aceptado, incluso si cambió el ID local."""
        numero = d.get('dorsal_lectura')
        if (self.dorsal is not None or not numero or not self.racha_limpia
                or d['confianza'] < .45 or not self.equipo_compatible(d)
                or not self.uniforme_confirmado(d)):
            return
        historial = self.lecturas_propias
        while historial and frame - historial[0][0] > 5 * self.fps:
            historial.popleft()
        if historial and frame - historial[-1][0] < max(2, round(.1 * self.fps)):
            return
        historial.append((frame, numero))
        self.dorsal_inicial = None
        if len(historial) >= 2 and historial[-2][1] == numero:
            self.dorsal_inicial = numero
            if len(historial) == 3 and historial[0][1] == numero:
                self.dorsal = numero

    def observar_dorsal_estable(self, d, frame):
        """Guarda una pista OCR secundaria sin cambiar el dorsal ni la galería."""
        if self.racha_limpia <= 1:
            self.lecturas_estables.clear()
        numero = d.get('dorsal_lectura')
        if (not numero or self.dorsal is not None or self.dorsal_reserva is not None
                or self.racha_limpia < max(4, round(.7 * self.fps))
                or self.confianza.valor < 90 or d['confianza'] < .60
                or not self.uniforme_confirmado(d) or not self.equipo_compatible(d)):
            return
        visual, profunda = self.confianza.medianas()
        if visual is None or visual < .60 or profunda is None or profunda < .62:
            return
        historia = self.lecturas_estables
        if historia and (numero != historia[-1][1] or frame - historia[0][0] > 2 * self.fps):
            historia.clear()
        if historia and frame - historia[-1][0] < max(2, round(.1 * self.fps)):
            return
        historia.append((frame, numero))
        if len(historia) == 4:
            self.dorsal_reserva = numero

    def retorno_por_dorsal(self, compatibles, frame):
        """Exige tres lecturas posteriores a la pérdida sobre una única pista."""
        if self.dorsal_reserva is None:
            return False
        for d in compatibles:
            numero = d.get('dorsal_lectura')
            if not numero or not self.limpia(d):
                continue
            raw = d['raw_id']
            if numero != self.dorsal_reserva:
                self.lecturas_retorno.pop(raw, None)
                continue
            historia = self.lecturas_retorno.setdefault(raw, deque(maxlen=3))
            if not historia or frame - historia[-1] >= max(2, round(.1 * self.fps)):
                historia.append(frame)
        self.lecturas_retorno = {raw: h for raw, h in self.lecturas_retorno.items()
                                 if frame - h[-1] <= self.fps}
        return len(self.lecturas_retorno) == 1 and any(
            len(h) == 3 and h[-1] == frame and frame - h[0] <= self.fps
            for h in self.lecturas_retorno.values())

    def actualizar(self, detecciones, frame, dimensiones):
        """Devuelve la caja aceptada o deja el ID reservado para la reaparición."""
        if self.dorsal is None and (not self.lecturas_propias or
                                    frame - self.lecturas_propias[-1][0] > 5 * self.fps):
            self.dorsal_inicial = None
        # La sospecha de salida es temporal. Conservar el borde para reconocer
        # una reentrada, pero permitir también la recuperación en el interior.
        if frame - self.ultimo_frame > 2 * self.fps:
            self.salida_probable = self.hacia_fuera = False
        self.registrar_movimiento_pistas(detecciones, frame)
        self.reentrada.actualizar(detecciones, frame, dimensiones, self.ultimo_frame)
        self.coexistencia.actualizar(detecciones, frame)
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
        self.torso.revisar(self, detecciones, frame)
        alternativas = self.intercambio.revisar(self, detecciones, frame)
        for d in detecciones:
            if d['raw_id'] in alternativas:
                d['intercambio'] = True
                # Tras una fusión sólo se habilita la comparación de este cuadro.
                # Conservar el historial ajeno hasta confirmar la transferencia.
                if d.get('tras_fusion'):
                    self.evidencia.setdefault('liberadas', []).append(str(d['raw_id']))
                elif self.otros.pop(d['raw_id'], None) is not None:
                    self.evidencia.setdefault('liberadas', []).append(str(d['raw_id']))
        self.companeros.depurar(frame)
        self.ids_visibles = {d['raw_id'] for d in detecciones}
        if frame <= self.intercambio.hasta or self.torso.bloqueado is not None or any(
                d['raw_id'] == self.ultimo_raw and not self.limpia(d) for d in detecciones):
            self.cruce_reciente = True
        observado = self.asociar(detecciones, frame, dimensiones)
        if observado is None:
            self.confianza.ausencia(frame - self.ultimo_frame, self.limite_cruce,
                                    self.salida_probable or not self.movimiento or self.estado == 'dorsal_ambiguo')
        if observado is not None:
            self.otros.pop(self.ultimo_raw, None)
            if not self.estabilizando and self.confianza.aprender and self.limpia(observado):
                self.coexistencia.registrar(observado, detecciones, frame)
            if (not self.estabilizando and self.racha_limpia >= 3 and self.ancla is not None
                    and self.equipo is not None and self.uniforme_confirmado(observado)):
                for d in detecciones:
                    if (d['raw_id'] >= 0 and d['raw_id'] != self.ultimo_raw
                            and d['confianza'] >= .35 and self.limpia(d)
                            and d['equipo'] == self.equipo and d.get('equipo_fuerte')
                            and self.equipo_compatible(d)):
                        self.companeros.recordar(d, frame)
            if self.limpia(observado):
                self.otros.update({d['raw_id']: (frame, d['box'].copy()) for d in detecciones
                                   if d['raw_id'] >= 0 and d['raw_id'] != self.ultimo_raw and self.limpia(d)})
        return observado

    def caja_estimada(self, frame, dimensiones):
        """Predicción exclusivamente gráfica. Nunca corrige Kalman ni alimenta la trayectoria."""
        gap = frame - self.ultimo_frame
        if (not self.movimiento or self.confianza.valor < 20 or self.salida_probable
                or self.torso.bloqueado is not None or frame <= self.intercambio.hasta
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
            # Una contradicción fuerte invalida incluso el ID local anterior.
            # Tampoco puede quedar como pista protegida ni ganar por dorsal.
            if d.get('arbitro'):
                self.descartar(raw, 'arbitro')
                continue
            if raw == self.ultimo_raw and frame <= self.intercambio.hasta:
                self.descartar(raw, 'intercambio')
                continue
            if raw == self.ultimo_raw and d.get('torso_aislado'):
                continuables.append(d)
                continue
            if d.get('veredicto_torso') == 'rival' or raw == self.torso.bloqueado:
                self.hipotesis.pop(raw, None)
                self.evidencia.setdefault('rivales', []).append(str(raw))
                continue
            conflicto = self.dorsal_contradictorio(d)
            if conflicto and self.error_ocr_aislado(d, frame):
                # Sólo permitir continuidad. No usar esta lectura para recuperar
                # un ID perdido ni para actualizar la galería o el dorsal.
                self.ultimo_dorsal_fiable = None
                self.evidencia['ocr_aislado'] = d['dorsal_lectura']
                continuables.append(d)
                continue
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
            # Evaluar también antes de la vía rápida del dorsal. Una lectura
            # errónea no debe imponerse a dos jugadores vistos por separado.
            if raw != self.ultimo_raw and self.coexistencia.conocida(raw, frame):
                self.descartar(raw, 'coexistencia')
                continue
            if filtrar_salto and raw != self.ultimo_raw:
                motivo = self.kalman.evaluar_salto(self.movimiento[-1][1], d['box'], gap / self.fps,
                                                   self.punto_cancha, d.get('punto_cancha'),
                                                   giro=self.cruce_reciente and gap > 1)
                # La dirección esperada puede seguir al árbitro. Conservar los
                # límites de desplazamiento en píxeles y en metros.
                if motivo in ('radio', 'direccion') and d.get('intercambio'):
                    motivo = None
                if motivo:
                    self.descartar(raw, motivo)
                    continue
            aptas.append(d)
        mismo_equipo = [d for d in aptas if d['confianza'] >= .40 and self.uniforme_confirmado(d)]
        # El respaldo sólo interviene después de una pérdida larga. El nuevo
        # tramo debe aportar su propio consenso OCR y una lectura actual.
        esperado = self.dorsal
        if (esperado is None and gap > self.limite_cruce and self.movimiento
                and self.dorsal_inicial in (None, self.dorsal_reserva)
                and self.retorno_por_dorsal(mismo_equipo, frame)):
            esperado = self.dorsal_reserva
        dorsales = [d for d in mismo_equipo if esperado is not None and d.get('dorsal_verificado')
                    and d.get('dorsal') == esperado and d.get('dorsal_lectura') == esperado and self.limpia(d)]
        if len(dorsales) == 1:
            if self.dorsal is None:
                self.dorsal = esperado
            return self.aceptar(dorsales[0], frame, dimensiones, 'dorsal')
        if len(dorsales) > 1:
            self.candidato = None
            return self.pausar(dimensiones, 'dorsal_ambiguo')

        # Tras una pérdida larga, dos lecturas iguales aportan respaldo.
        # Si el dorsal no se ve, el candidato necesita evidencia visual y
        # continuidad propias antes de tomar la identidad.
        if self.dorsal is not None and (not self.movimiento or gap > 3 * self.fps):
            repetidos = [d for d in mismo_equipo
                         if d.get('dorsal_repetido') == self.dorsal and self.limpia(d)]
            if len(repetidos) > 1:
                self.candidato = None
                self.hipotesis.clear()
                return self.pausar(dimensiones, 'dorsal_ambiguo')

            elegibles = [d for d in mismo_equipo if self.limpia(d)
                         and (d['raw_id'] not in self.otros
                              or d.get('dorsal_repetido') == self.dorsal)]
            ids_elegibles = {d['raw_id'] for d in elegibles}
            self.hipotesis = {raw: pista for raw, pista in self.hipotesis.items()
                             if raw in ids_elegibles}
            if not elegibles:
                self.candidato = None
                return self.pausar(dimensiones)
            return self.reaparecer(elegibles, frame, dimensiones, perdida_larga_con_dorsal=True)

        continua = self.continuar(continuables, detecciones, frame)
        if continua is not None:
            fuente = 'continuidad'
            if not self.limpia(continua):
                fuente = 'continuidad_parcial'
            elif self.estado == 'solape' or frame > self.ultimo_frame + 1:
                fuente = 'continuidad_tras_cruce'
            return self.aceptar(continua, frame, dimensiones, fuente)
        base = aptas if self.ancla is None else mismo_equipo
        libres = [d for d in base if d['raw_id'] not in self.otros or d.get('tras_fusion')]
        if self.usar_pesos_blanco() and filtrar_salto:
            # Aunque el verificador haya bloqueado temporalmente el ID local,
            # su caja puede seguir cerca de la última posición observada.
            # No transferir a un compañero alejado mientras siga ahí.
            pista_previa = next((d for d in detecciones if d['raw_id'] == self.ultimo_raw), None)
            if (pista_previa is not None and not pista_previa.get('arbitro')
                    and pista_previa['equipo'] in (None, self.equipo)
                    and not self.dorsal_contradictorio(pista_previa)
                    and self.kalman.distancia(pista_previa['box']) <= .55):
                libres = [d for d in libres if d['raw_id'] == self.ultimo_raw
                          or SeguimientoJugadores.iou(d['box'], pista_previa['box']) >= .30]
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
                vista = VistaApariencia.desde_deteccion(d, frame)
                comparacion = comparar(self.ancla, vista)
                if (limpia and (gap > 1 or self.estado == 'solape' or self.estabilizando)
                        and self.companeros.reconoce(vista, comparacion, comparacion)):
                    self.descartar(d['raw_id'], 'companero')
                    continue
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

    def enlazar_pista(self, d, vista, candidatos, frame):
        """Transfiere votos sólo si hay una única continuación de una pista ausente."""
        posibles = []
        numero = d.get('dorsal_lectura') or d.get('dorsal_repetido')
        for p in self.hipotesis.values():
            if (p.raw in self.ids_visibles or p.vista is None or not p.votos
                    or not 0 < frame - p.frame <= max(2, round(.16 * self.fps))
                    or (numero and p.numero and numero != p.numero)
                    or SeguimientoJugadores.iou(p.caja, d['box']) < .50):
                continue
            if any(otra['raw_id'] != d['raw_id'] and
                   SeguimientoJugadores.iou(p.caja, otra['box']) >= .30 for otra in candidatos):
                continue
            similitud = comparar(p.vista, vista)
            if similitud.apariencia >= .78 and similitud.puntaje >= .80:
                posibles.append(p)
        if len(posibles) != 1:
            return None
        pista = posibles[0]
        del self.hipotesis[pista.raw]
        pista.raw = d['raw_id']
        pista.inicio_id = frame
        pista.votos_borde.clear()
        return pista

    def criterio_votos(self, lider, cerca, disputa, evidencia_fuerte, reid=None):
        """Devuelve el mínimo de votos y la fracción exigida en la ventana."""
        competencia = disputa or (self.margen is not None and self.margen < .075)
        cambio = lider.raw != self.ultimo_raw
        if not cerca or competencia or (cambio and reid is not None and reid < .62):
            return 3, 2 / 3
        # Nunca confirmar un ID nuevo con una única observación. Un ID
        # conocido también necesita respaldo si su confianza se agotó.
        mismo = lider.raw == self.ultimo_raw and self.confianza.valor >= 20
        if evidencia_fuerte:
            return (1 if mismo else 2), .50
        return 2, 2 / 3

    @staticmethod
    def voto_reid_lejano(reid, apariencia, ancla_reid, extendida, flexibilidad, coincide):
        """Usa la misma comparación ponderada para ordenar y votar sin geometría."""
        umbral = min(.82 if extendida else .84, .84 - .06 * flexibilidad)
        if not coincide:
            umbral = max(.80, umbral)
        return (reid >= umbral and apariencia >= .70
                and (ancla_reid is None or ancla_reid >= .70))

    def usar_pesos_blanco(self):
        """Identifica la camiseta blanca por su centro LAB claro y neutro."""
        if self.uniformes_azul_blanco:
            return self.equipo == 1
        perfil = self.torso.perfiles.get(self.equipo)
        return (perfil is not None and perfil.centro[0] >= 128.
                and np.linalg.norm(perfil.centro[1:] - 128.) <= 20.)

    def registrar_movimiento_pistas(self, detecciones, frame):
        """Conserva sólo las últimas cajas limpias de cada pista local."""
        self.movimiento_pistas = {raw: muestras for raw, muestras in self.movimiento_pistas.items()
                                  if frame - muestras[-1][0] <= max(3, round(.18 * self.fps))}
        for d in detecciones:
            raw = d['raw_id']
            if raw < 0 or d['confianza'] < .35 or not self.limpia(d):
                continue
            muestras = self.movimiento_pistas.setdefault(raw, deque(maxlen=3))
            # Un salto grande de caja puede indicar que el ID se reutilizó.
            if muestras and SeguimientoJugadores.iou(muestras[-1][1], d['box']) < .20:
                muestras.clear()
            muestras.append((frame, d['box'].copy()))

    def reaparecer(self, candidatos, frame, dimensiones, original=None, *, perdida_larga_con_dorsal=False):
        gap = frame - self.ultimo_frame
        limite = self.limite_cruce
        cerca = bool(self.movimiento) and not (self.salida_probable or self.hacia_fuera) and gap <= limite
        rumbo_elegido = None
        if (cerca and self.movimiento_limpio
                and self.ultimo_frame - self.movimiento_limpio[-1][0] <= max(1, round(.20 * self.fps))):
            rumbo_elegido = rumbo_reciente(self.movimiento_limpio, self.fps)
        if not cerca and self.ventana_espacial:
            self.hipotesis.clear()
        self.ventana_espacial = cerca
        anterior = self.candidato
        self.candidato = None
        if self.ancla is None:
            if self.confianza.valor < 20 or not cerca or gap > max(4, round(.55 * self.fps)):
                return self.pausar(dimensiones)
            vecinas = [d for d in candidatos if self.kalman.distancia(d['box']) < .4]
            if (len(vecinas) == 1 and vecinas[0]['raw_id'] == self.ultimo_raw
                    and self.limpia(vecinas[0]) and vecinas[0]['confianza'] >= .45):
                return self.aceptar(vecinas[0], frame, dimensiones, 'pista_inicial')
            return self.pausar(dimensiones)
        reserva = max(3, round(SEGUNDOS_RESERVA_LIDER * self.fps))
        ventana = max(reserva + 4, round(.65 * self.fps))
        for pista in self.hipotesis.values():
            pista.envejecer(frame, reserva, ventana)
        self.hipotesis = {raw: p for raw, p in self.hipotesis.items() if p.muestras}
        radio_base = .55 + .55 * gap / self.fps
        giro = cerca and self.cruce_reciente and gap > 1
        radio = radio_base + (min(.55, .55 * gap / self.fps) if giro else 0.)
        # La caja original puede estar parcialmente cubierta por un tercero.
        # Conservarla como referencia geométrica sin aprender del recorte mezclado.
        proteger = False
        if cerca and original is not None:
            error = self.kalman.distancia(original['box'])
            escala = (original['box'][3] - original['box'][1]) / self.kalman.altura
            proteger = error <= min(.85, radio_base) and .5 <= escala <= 1.7
            self.evidencia.update(original=self.ultimo_raw, error_original=error,
                                  original_limpia=self.limpia(original), protegida=proteger)
            utilizable = self.limpia(original) and self.equipo_compatible(original)
            if proteger and not utilizable and gap <= max(4, round(.6 * self.fps)):
                if anterior is not None and anterior.raw in self.hipotesis:
                    self.candidato = anterior
                return self.pausar(dimensiones, 'cruce')
            if proteger and utilizable and original['confianza'] >= .40:
                if all(d['raw_id'] != self.ultimo_raw for d in candidatos):
                    candidatos.append(original)
        actuales = {}
        # Entre 1,5 y 5 s sin observación baja gradualmente el umbral visual.
        # Un corte o una salida por el borde conservan la exigencia de reentrada.
        flexibilidad = 0.
        if self.movimiento and not (self.salida_probable or self.hacia_fuera):
            flexibilidad = min(1., max(0., (gap / self.fps - SEGUNDOS_CRUCE) / 3.5))
        extendida = (self.cruces_largos and bool(self.movimiento) and gap <= 3 * self.fps
                     and not (self.salida_probable or self.hacia_fuera))
        referencias = (self.ancla, *self.galeria)
        pesos_blanco = self.usar_pesos_blanco()
        if pesos_blanco:
            minimo_equipo, peso_inferior = (.82 if extendida else .84), 0.
        else:
            minimo_equipo, peso_inferior = self.companeros.calibrar(self.ancla)
        self.evidencia.update(minimo_equipo=minimo_equipo, peso_inferior=peso_inferior)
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
            if cambio and rumbo_elegido is not None:
                rumbo_candidato = rumbo_reciente(self.movimiento_pistas.get(raw, ()), self.fps)
                if rumbo_candidato is not None and rumbo_elegido @ rumbo_candidato <= -.55:
                    self.descartar(raw, 'rumbo_opuesto')
                    continue
            if usar_osnet and not profundas and (not cerca or cambio or self.confianza.valor < 20):
                # Esperar la próxima extracción sin repetir votos de la caché.
                continue
            disponibles = profundas or comparaciones
            con_pose = [c for c in disponibles if c.partes_pose]
            mejor = max(con_pose or disponibles, key=lambda c: c.puntaje)
            ancla = comparaciones[0]
            if self.companeros.reconoce(actual, ancla, mejor):
                self.descartar(raw, 'companero')
                continue
            # El equipo blanco usa la mejor vista, como en la revisión 51088dd.
            apariencia = mejor.apariencia if pesos_blanco else .65 * ancla.apariencia + .35 * mejor.apariencia
            # Reforzar piernas y zapatillas sólo cuando distinguen al elegido
            # de sus compañeros y están visibles en la vista del clic.
            if cambio and ancla.detalle_inferior is not None:
                apariencia += peso_inferior * (ancla.detalle_inferior - apariencia)
            reid = mejor.reid
            if not pesos_blanco and ancla.reid is not None and reid is not None:
                reid = .65 * ancla.reid + .35 * reid
            numero = d.get('dorsal_lectura') or d.get('dorsal_repetido')
            esperado = self.dorsal or self.dorsal_inicial
            coincide = esperado is not None and d.get('dorsal_repetido') == esperado
            sin_dorsal = perdida_larga_con_dorsal and not coincide
            penalidad = 0.
            respaldo = False
            if cerca and cambio:
                # Si la pista original sigue siendo plausible, exigir más
                # evidencia visual para transferir la identidad.
                minimo_osnet = .82 if proteger else .62
                minimo_visual = .70 if proteger else .64
                if d.get('tras_fusion') and not proteger:
                    minimo_visual = .60
                # Una vista lateral puede bajar OSNet. Compensar el déficit
                # con apariencia regional y, si existe, un dorsal ya aprendido.
                if reid is not None:
                    penalidad = max(0., minimo_osnet - reid)
                    minimo_visual += .75 * penalidad - (.05 if coincide else 0.)
                # Una vista de espalda puede fallar frente al clic de perfil.
                # Sólo recuperar por este camino tras pasar los vetos de identidad.
                if (giro and not proteger and reid is not None and apariencia < minimo_visual
                        and distancia <= radio and d['confianza'] >= .50):
                    reciente = self.recientes.comparar(actual, frame)
                    if reciente is not None:
                        self.evidencia.setdefault('comparaciones_giro', []).append(
                            f'{raw}={apariencia:.3f}/{reid:.3f}/{reciente.apariencia:.3f}/{reciente.reid:.3f}')
                        if self.recientes.respalda(reciente, apariencia, reid):
                            respaldo = True
                            apariencia = reciente.apariencia
                            reid = reciente.reid
                            penalidad = 0.
                            minimo_visual = .64
                if apariencia < (minimo_visual if reid is not None else .76):
                    self.descartar(raw, 'apariencia')
                    continue
                if mejor.reid is None and mejor.regiones < 2:
                    self.descartar(raw, 'regiones')
                    continue
            pista = self.hipotesis.get(raw)
            if pista is None and cerca and not proteger and cambio:
                pista = self.enlazar_pista(d, actual, candidatos, frame)
            if (pista is None or not pista.compatible(d, actual, frame, self.fps)
                    or (numero and pista.numero and numero != pista.numero)):
                pista = Candidato(raw, frame, d['box'].copy())
            self.hipotesis[raw] = pista
            pista.vista = actual
            pista.numero = numero or pista.numero
            pista.frame, pista.caja = frame, d['box'].copy()

            if cerca:
                # El centro previsto domina durante un cruce. OSNet sólo aporta
                # una fracción del puntaje y puede faltar en recortes pequeños.
                posicion = np.exp(-.5 * (distancia / radio) ** 2)
                visual = apariencia if reid is None else .55 * apariencia + .45 * reid
                puntaje = .62 * posicion + .38 * visual - .25 * penalidad + (.06 if coincide else 0.)
                escala = (d['box'][3] - d['box'][1]) / self.kalman.altura
                radio_voto = max(radio, .95) if d.get('intercambio') else radio
                voto = (distancia <= radio_voto and .55 <= escala <= 1.65
                        and apariencia >= .54 and d['confianza'] >= .40)
                if not cambio and self.confianza.valor < 20:
                    # Tras una contradicción persistente exigir que se revierta
                    # antes de rehabilitar el ID, sin tratarlo como un extraño.
                    voto = (voto and distancia <= .5 * radio and mejor.apariencia >= .64
                            and (mejor.reid is None or mejor.reid >= .55))
            else:
                puntaje = apariencia if reid is None else .77 * reid + .23 * apariencia
                if mejor.reid is None:
                    voto = (mejor.regiones >= 3 and ancla.apariencia >= .80
                            and mejor.apariencia >= .93 - .04 * flexibilidad)
                elif pesos_blanco:
                    voto = (reid >= minimo_equipo and apariencia >= .70
                            and (ancla.reid is None or ancla.reid >= .70))
                else:
                    voto = self.voto_reid_lejano(reid, apariencia, ancla.reid, extendida,
                                                  flexibilidad, coincide)
                    if cambio and not coincide and reid < minimo_equipo:
                        voto = False
                if mejor.detalle_inferior is not None and mejor.detalle_inferior < .60:
                    voto = False
            if sin_dorsal:
                # Después de una pérdida larga, no extrapolar el rumbo viejo.
                # El historial de la caja candidata se reinicia si pega un
                # salto y contiene sólo detecciones limpias compensadas.
                muestras = self.movimiento_pistas.get(raw, ())
                voto = (voto and len(muestras) == 3
                        and muestras[-1][0] == frame
                        and frame - muestras[0][0] <= max(2, round(.25 * self.fps))
                        and d['confianza'] >= .50
                        and (reid is None or apariencia >= .74))
            penalidad_ajena = self.companeros.penalidad_trayectoria(d, actual, frame)
            if penalidad_ajena and not coincide:
                puntaje -= penalidad_ajena
                if penalidad_ajena >= .06:
                    voto = False
            pista.muestras.append((frame, puntaje, voto))
            if respaldo and voto:
                pista.ultimo_voto_giro = frame
            fuerte = (cerca and distancia <= .60 * radio_base and d['confianza'] >= .55
                      and apariencia >= .74 and (reid >= .72 if reid is not None else
                                                 apariencia >= .84 and mejor.regiones >= 2))
            actuales[raw] = (d, mejor, distancia, fuerte, reid)

        # Un rival que acaba de quedar tapado aún cuenta para el margen, pero
        # sólo una observación nueva puede confirmar la recuperación.
        vecinas = [raw for raw, (_, _, error, _, _) in actuales.items() if cerca and error <= radio]
        disputa = proteger or len(vecinas) > 1

        def puntaje_ajustado(pista):
            penalizacion = .10 if disputa and pista.raw != self.ultimo_raw else 0.
            ausencia = max(0, frame - pista.frame - 2)
            return pista.puntaje - penalizacion - .20 * ausencia / ventana

        # Una caída breve de confianza no convierte al segundo en ganador.
        # Después de la reserva la hipótesis sigue compitiendo con peso decreciente.
        if (cerca and anterior is not None and anterior.raw not in actuales
                and self.hipotesis.get(anterior.raw) is anterior and anterior.votos >= 2):
            if frame - anterior.frame <= reserva:
                self.candidato = anterior
                return self.pausar(dimensiones, 'confirmando')
        ranking = sorted((p for p in self.hipotesis.values()
                          if frame - p.frame <= 2 or (cerca and p.votos >= 2)),
                         key=puntaje_ajustado, reverse=True)
        if not ranking:
            return self.pausar(dimensiones)
        self.candidato = lider = ranking[0]
        if lider.raw not in actuales:
            return self.pausar(dimensiones, 'confirmando')
        d, mejor, distancia, fuerte, reid = actuales[lider.raw]
        sin_dorsal = perdida_larga_con_dorsal and d.get('dorsal_repetido') != self.dorsal
        self.evidencia.update(raw=lider.raw, distancia=distancia, apariencia=mejor.apariencia,
                              osnet=mejor.reid, voto=lider.muestras[-1][2], votos=lider.votos,
                              partes_pose=mejor.partes_pose)
        margen_minimo = .055 if cerca else .045 if mejor.reid is not None else .06
        transferencia = disputa and lider.raw != self.ultimo_raw
        if transferencia:
            margen_minimo = .075
        if sin_dorsal:
            margen_minimo = max(margen_minimo, .07)
        if proteger and transferencia and self.ultimo_raw not in actuales:
            # Mientras la pista siga cerca y tapada, evitar transferir por descarte.
            return self.pausar(dimensiones, 'cruce')
        if len(ranking) > 1:
            self.margen = puntaje_ajustado(lider) - puntaje_ajustado(ranking[1])
            self.evidencia.update(segundo=ranking[1].raw)
        requeridos, proporcion = self.criterio_votos(
            lider, cerca, transferencia or len(vecinas) > 1, fuerte, reid)
        # El siguiente cuadro puede volver a mostrar el perfil del clic.
        # Conservar el requisito mientras quede un voto por giro en la ventana.
        por_giro = lider.ultimo_voto_giro >= lider.muestras[0][0]
        if por_giro:
            requeridos, proporcion = 3, 2 / 3
            self.evidencia['respaldo_giro'] = True
        self.evidencia.update(requeridos=requeridos, proporcion=proporcion,
                              evaluaciones=len(lider.muestras), votos_propios=lider.votos_propios,
                              reid_ponderado=reid)
        if self.margen is not None and self.margen < margen_minimo:
            return self.pausar(dimensiones, 'apariencia_ambigua')
        # Dos lecturas independientes pueden confirmar una entrada por el
        # mismo borde. Ambas deben ganar frente a los demás con margen amplio.
        if (self.reentrada.borde is not None and lider.raw in self.reentrada.entradas
                and lider.muestras[-1][2] and mejor.reid is not None and mejor.reid >= .86
                and mejor.apariencia >= .75 and d['confianza'] >= .60
                and (self.margen is None or self.margen >= .06)):
            if lider.votos_borde and frame - lider.votos_borde[-1] > max(3, round(.20 * self.fps)):
                lider.votos_borde.clear()
            lider.votos_borde.append(frame)
            hacia_dentro = self.reentrada.hacia_dentro(d, dimensiones)
            self.evidencia.update(votos_borde=len(lider.votos_borde), hacia_dentro=hacia_dentro)
            if len(lider.votos_borde) >= 2 and hacia_dentro:
                return self.aceptar(d, frame, dimensiones, 'reentrada')
        if (lider.muestras[-1][2] and lider.votos >= requeridos
                and lider.votos_propios >= (3 if por_giro or sin_dorsal else min(2, requeridos))
                and lider.votos / len(lider.muestras) >= proporcion):
            fuente = 'kalman' if cerca else 'apariencia'
            if sin_dorsal:
                fuente = 'apariencia_sin_dorsal'
            return self.aceptar(d, frame, dimensiones, fuente)
        return self.pausar(dimensiones, 'confirmando' if lider.votos else 'buscando')

    def pausar(self, dimensiones, motivo='buscando'):
        self.racha_limpia = 0
        self.provisionales.limpiar()
        # Una caja histórica desplazada por el paneo no demuestra una salida.
        self.salida_probable = self.hacia_fuera
        if self.estado != 'corte' or motivo != 'buscando':
            self.estado = 'fuera_de_camara' if self.salida_probable and motivo == 'buscando' else motivo
        self.fuente = None
        return None

    def aceptar(self, deteccion, frame, dimensiones, fuente):
        self.lecturas_retorno.clear()
        if fuente == 'dorsal':
            self.ultimo_dorsal_fiable = frame
        elif self.ultimo_raw != deteccion['raw_id'] or frame != self.ultimo_frame + 1:
            self.ultimo_dorsal_fiable = None
        if self.evidencia.get('ocr_aislado') is not None or deteccion.get('torso_aislado'):
            self.confianza.aprender = False
        if deteccion['raw_id'] != self.ultimo_raw:
            self.intercambio = IntercambioPistas(self.fps)
        self.torso.bloqueado = None
        if not fuente.startswith('continuidad'):
            self.confianza.reiniciar(100 if fuente in ('clic', 'dorsal') else 80)
            self.confianza.aprender = fuente == 'clic'
        reconectado = fuente != 'clic' and (self.ultimo_frame != frame - 1 or not self.movimiento
                                           or self.ultimo_raw != deteccion['raw_id'])
        if reconectado or fuente == 'continuidad_tras_cruce':
            # Un intercambio de jugadores puede conservar el mismo ID local.
            self.estabilizando = True
            self.racha_limpia = 0
        if reconectado:
            self.recuperaciones += 1
            self.movimiento.clear()
            self.movimiento_limpio.clear()
            self.ultimo_centro_imagen = None
        self.candidato = None
        self.hipotesis.clear()
        self.salida_probable = False
        limpia = self.limpia(deteccion)
        self.cruce_reciente = not limpia
        self.evidencia['regiones_pose'] = ','.join(deteccion.get('pose', {}))
        self.racha_limpia = self.racha_limpia + 1 if limpia and self.confianza.aprender else 0
        self.registrar_vista_reciente(deteccion, frame)
        self.observar_dorsal_estable(deteccion, frame)
        if (self.estabilizando and self.racha_limpia >= max(4, round(SEGUNDOS_ESTABILIZACION * self.fps))
                and deteccion['confianza'] >= .45 and self.uniforme_confirmado(deteccion)):
            # Sólo reabrir el aprendizaje si sigue pareciéndose al seleccionado.
            vista = VistaApariencia.desde_deteccion(deteccion, frame)
            if self.ancla is None:
                self.estabilizando = False
            else:
                referencia = comparar(self.ancla, vista)
                self.estabilizando = not (referencia.apariencia >= .74 and
                                          (referencia.reid is None or referencia.reid >= .78))
        if not reconectado and not self.estabilizando:
            self.aprender_dorsal(deteccion, frame)
        self.estado = 'visible' if limpia else 'solape'
        self.fuente = fuente
        caja = deteccion['box'].copy()
        conservar_prediccion = fuente in ('kalman', 'continuidad_tras_cruce')
        # Tras una recuperación lejos de la predicción, una velocidad obsoleta
        # puede descartar incluso una caja casi idéntica en el cuadro siguiente.
        if reconectado and fuente == 'kalman' and self.kalman.distancia(caja) > .75:
            conservar_prediccion = False
        self.kalman.observar(caja, parcial=not limpia,
                             reiniciar=fuente == 'clic' or (reconectado and not conservar_prediccion))
        self.movimiento.append((frame, caja))
        if limpia:
            self.movimiento_limpio.append((frame, caja))
        self.ultimo_frame, self.ultimo_raw = frame, deteccion['raw_id']
        self.registrar_borde(caja, dimensiones)
        if limpia and self.confianza.aprender and not self.estabilizando and not reconectado:
            self.actualizar_referencias(deteccion, frame)
        verificado = (self.dorsal is not None and deteccion.get('dorsal_verificado', False)
                      and deteccion.get('dorsal') == self.dorsal)
        return dict(deteccion, jugador_id=self.id, equipo=self.equipo, dorsal=self.dorsal,
                    dorsal_verificado=verificado, ocluido=not limpia)

    def registrar_vista_reciente(self, d, frame):
        """Publica vistas temporales sólo después de una racha limpia del mismo ID."""
        if self.racha_limpia <= 1:
            self.provisionales.limpiar()
        if (not self.reid_activo or self.racha_limpia < 4 or self.confianza.valor < 90
                or d['confianza'] < .55 or not self.equipo_compatible(d)
                or not self.uniforme_confirmado(d) or self.ancla is None):
            return
        vista = VistaApariencia.desde_deteccion(d, frame)
        if vista.reid is None:
            return
        referencia = comparar(self.ancla, vista)
        if referencia.apariencia < .52 or (referencia.reid is not None and referencia.reid < .55):
            return
        self.provisionales.registrar(vista, frame, d['raw_id'])
        if (self.racha_limpia >= max(4, round(SEGUNDOS_ESTABILIZACION * self.fps))
                and len(self.provisionales.vistas) >= 2):
            # Mientras el aprendizaje permanente siga congelado, exigir una
            # tercera vista y continuidad visual entre las muestras del giro.
            if self.estabilizando:
                previas = self.provisionales.comparar(vista, frame)
                if previas is None or previas.reid < .78 or previas.apariencia < .65:
                    return
            self.recientes = self.provisionales.copia()

    def registrar_borde(self, caja, dimensiones):
        centro = SeguimientoJugadores.centro(caja)
        anterior = self.ultimo_centro_imagen
        self.ultimo_centro_imagen = centro
        self.hacia_fuera = False
        self.reentrada.borde = None
        self.reentrada.entradas.clear()
        if anterior is None:
            self.reentrada.pasos.clear()
        else:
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
        if self.torso.referencia is None and self.recuperaciones == 0:
            self.torso.referencia = deteccion.get('perfil_torso')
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
