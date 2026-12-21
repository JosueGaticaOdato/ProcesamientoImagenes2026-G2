"""Referencias de compañeros observados junto al jugador seleccionado."""

from collections import deque

import numpy as np

from identidad.apariencia_individual import VistaApariencia, comparar
from video.movimiento_camara import centro_predicho, trasladar_caja


class MemoriaCompaneros:
    def __init__(self, fps):
        self.fps = fps
        self.intervalo = max(2, round(.18 * fps))
        self.vigencia = round(4 * fps)
        self.vistas = {}
        self.trayectorias = {}

    def limpiar(self):
        self.vistas.clear()
        self.trayectorias.clear()

    def compensar(self, matriz):
        """Mantiene las posiciones previas en las coordenadas de la cámara actual."""
        for raw, historia in self.trayectorias.items():
            self.trayectorias[raw] = deque(
                ((i, trasladar_caja(caja, matriz)) for i, caja in historia), maxlen=5)

    def recordar(self, deteccion, frame):
        """Conserva hasta tres vistas espaciadas de una pista limpia."""
        raw = deteccion['raw_id']
        historia = self.trayectorias.setdefault(raw, deque(maxlen=5))
        if historia and frame - historia[-1][0] > .5 * self.fps:
            historia.clear()
            self.vistas.pop(raw, None)
        historia.append((frame, deteccion['box'].copy()))
        grupo = self.vistas.setdefault(raw, deque(maxlen=3))
        vista = VistaApariencia.desde_deteccion(deteccion, frame)
        if grupo and frame - grupo[-1][0] < self.intervalo:
            if grupo[-1][1].reid is None and vista.reid is not None:
                grupo[-1] = (frame, vista)
            return
        grupo.append((frame, vista))

    def depurar(self, frame):
        for raw, grupo in list(self.vistas.items()):
            while grupo and frame - grupo[0][0] > self.vigencia:
                grupo.popleft()
            if not grupo:
                del self.vistas[raw]
                self.trayectorias.pop(raw, None)

    def calibrar(self, ancla):
        """Contrasta el elegido con dos o más compañeros vistos por separado.

        Cada pista aporta una mediana. Una camiseta parecida no alcanza para
        bajar el umbral de recuperación ni para cambiar la identidad.
        """
        osnet, piernas = {}, {}
        for raw, grupo in self.vistas.items():
            if len(grupo) < 2:
                continue
            pares = [comparar(ancla, vista) for _, vista in grupo]
            profundas = [p.reid for p in pares if p.reid is not None]
            inferiores = [p.detalle_inferior for p in pares if p.detalle_inferior is not None]
            if len(profundas) >= 2:
                osnet[raw] = float(np.median(profundas))
            if len(inferiores) >= 2:
                piernas[raw] = float(np.median(inferiores))

        def simultaneas(valores):
            # Dos IDs sucesivos pueden ser la misma persona tras un cruce.
            cuadros = {raw: {i for i, _ in self.trayectorias.get(raw, ())} for raw in valores}
            return [valor for raw, valor in valores.items()
                    if any(raw != otro and cuadros[raw] & vistos for otro, vistos in cuadros.items())]

        profundas = simultaneas(osnet)
        detalles = simultaneas(piernas)
        minimo = float(np.clip(max(profundas) + .02, .80, .84)) if profundas else .80
        peso = float(np.clip(.85 - np.median(detalles), 0., .12)) if detalles else 0.
        return minimo, peso

    def penalidad_trayectoria(self, d, actual, frame):
        """Un ID ajeno que sigue su propia carrera pierde prioridad, salvo cambio visual."""
        raw = d['raw_id']
        historia = self.trayectorias.get(raw)
        if not historia or len(historia) < 3 or len(self.vistas[raw]) < 2:
            return 0.
        demora = (frame - historia[-1][0]) / self.fps
        if not 0 < demora <= 2.:
            return 0.
        centro = centro_predicho(historia, frame, horizonte=round(.45 * self.fps))
        caja = d['box']
        altura = max(1., caja[3] - caja[1])
        error = np.linalg.norm((caja[:2] + caja[2:]) / 2 - centro) / altura
        if error > .35 + .55 * demora:
            return 0.
        afinidades = [comparar(v, actual).puntaje for _, v in self.vistas[raw]]
        if sum(a >= .78 for a in afinidades) < 2:
            return 0.
        return .15 * (1. - demora / 2.)

    def reconoce(self, actual, ancla, mejor):
        """Exige dos vistas del mismo compañero y compara señales equivalentes."""
        for grupo in self.vistas.values():
            if len(grupo) < 2:
                continue
            coincidencias = 0
            for _, vista in grupo:
                otra = comparar(vista, actual)
                if otra.reid is not None and ancla.reid is not None and mejor.reid is not None:
                    propio = .65 * ancla.puntaje + .35 * mejor.puntaje
                    superior = otra.puntaje >= max(.80, propio + .045)
                else:
                    propio = .65 * ancla.apariencia + .35 * mejor.apariencia
                    superior = otra.regiones >= 2 and otra.apariencia >= max(.88, propio + .075)
                if superior:
                    coincidencias += 1
                    if coincidencias >= 2:
                        return True
        return False
