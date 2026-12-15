"""Acumula posiciones proyectadas sobre la cancha y representa los segmentos observados. Usa NumPy y OpenCV para mantener datos, dibujar el recorrido y generar salidas JSON y mapas de calor."""
import json

import cv2
import numpy as np

from analitica.mapa_calor import guardar_mapa_calor
from analitica.metricas_movimiento import resumir_movimiento


class RecorridoCancha:
    lado_zona_m = 2
    pixeles_por_metro = 21
    azul_recorrido = (208, 87, 17)

    def __init__(self, fps):
        self.fps = fps
        self.campo = np.full((390, 640, 3), (31, 28, 26), np.uint8)
        p = self.pixel
        self.marcaciones = np.zeros(self.campo.shape[:2], np.uint8)
        cv2.rectangle(self.campo, p((0, 0)), p((28, 15)), (147, 187, 223), -1)
        for fila in range(30):
            y = fila * .5
            if fila % 2:
                cv2.rectangle(self.campo, p((0, y)), p((28, y + .5)), (153, 194, 229), -1)
            for x in range(fila % 3 + 1, 28, 3):
                cv2.line(self.campo, p((x, y)), p((x, y + .5)), (141, 182, 218), 1, cv2.LINE_AA)
        marcas = self.marcaciones
        cv2.rectangle(marcas, p((0, 0)), p((28, 15)), 255, 2, cv2.LINE_AA)
        cv2.line(marcas, p((14, 0)), p((14, 15)), 255, 2, cv2.LINE_AA)
        cv2.circle(marcas, p((14, 7.5)), 38, 255, 2, cv2.LINE_AA)
        for base, sentido in ((0, 1), (28, -1)):
            aro = base + sentido * 1.575
            limites = (p((min(base, base + sentido * 5.8), 5.05)),
                       p((max(base, base + sentido * 5.8), 9.95)))
            cv2.rectangle(self.campo, *limites, (63, 58, 116), -1)
            cv2.rectangle(marcas, *limites, 255, 2, cv2.LINE_AA)
            cv2.circle(marcas, p((base + sentido * 5.8, 7.5)), 38, 255, 2, cv2.LINE_AA)
            angulo = np.arcsin((7.5 - .9) / 6.75)
            arco = [p((aro + sentido * 6.75 * np.cos(a), 7.5 + 6.75 * np.sin(a)))
                    for a in np.linspace(-angulo, angulo, 101)]
            cv2.polylines(marcas, [np.int32([p((base, .9)), *arco, p((base, 14.1))])],
                          False, 255, 2, cv2.LINE_AA)
            cv2.ellipse(marcas, p((aro, 7.5)), (27, 27), 0 if sentido == 1 else 180,
                        -90, 90, 255, 1, cv2.LINE_AA)
            cv2.line(marcas, p((base + sentido * 1.2, 6.6)), p((base + sentido * 1.2, 8.4)),
                     255, 2, cv2.LINE_AA)
            cv2.circle(marcas, p((aro, 7.5)), 5, 255, 1, cv2.LINE_AA)
        self.campo = self.superponer_marcas(self.campo)
        self.limpiar()

    def superponer_marcas(self, imagen):
        alfa = .90 * self.marcaciones[:, :, None].astype(np.float32) / 255
        return np.uint8(imagen * (1 - alfa) + 253 * alfa)

    @staticmethod
    def pixel(punto):
        return (26 + round(punto[0] * 21), 23 + round(punto[1] * 21))

    def limpiar(self):
        self.lienzo = self.campo.copy()
        self.contiene_puntos = False
        self.anterior = None
        self.salto = None
        self.cuadros_con_posicion = 0
        self.intervalos_medidos = 0
        self.distancia_m = 0.
        self.ocupacion = np.zeros((8, 14), dtype=np.int64)
        self.densidad = np.zeros(self.campo.shape[:2], dtype=np.float32)
        cv2.line(self.lienzo, (27, 364), (50, 364), self.azul_recorrido, 2, cv2.LINE_AA)
        cv2.putText(self.lienzo, 'Recorrido observado', (60, 369), cv2.FONT_HERSHEY_SIMPLEX,
                    .42, (220, 228, 234), 1, cv2.LINE_AA)

    def trazar(self, a, b):
        escala = 16
        puntos = [tuple(round(v * escala) for v in (26 + p[0] * self.pixeles_por_metro,
                                                    23 + p[1] * self.pixeles_por_metro))
                  for p in (a, b)]
        if puntos[0] != puntos[1]:
            cv2.line(self.lienzo, *puntos, self.azul_recorrido, 2, cv2.LINE_AA, shift=4)

    def cortar(self):
        self.anterior = self.salto = None

    def observar(self, frame, punto):
        """Acumula una posición proyectada y mide solo intervalos consecutivos."""
        if punto is None:
            self.anterior = self.salto = None
            return
        if self.anterior is not None:
            anterior_frame, anterior = self.anterior
            distancia = np.linalg.norm(punto - anterior)
            if distancia > .22 + 9 * (frame - anterior_frame) / self.fps:
                # Exigir dos mediciones compatibles en el nuevo lugar y cortar la linea.
                if self.salto is None or np.linalg.norm(punto - self.salto) > .22 + 9 / self.fps:
                    self.salto = punto
                    return
                self.anterior = None
            elif frame == anterior_frame + 1:
                self.trazar(anterior, punto)
                self.intervalos_medidos += 1
                self.distancia_m += float(distancia)
        self.contiene_puntos = True
        self.cuadros_con_posicion += 1
        alto, ancho = self.ocupacion.shape
        x, y = np.floor(np.asarray(punto) / self.lado_zona_m).astype(int)
        self.ocupacion[np.clip(y, 0, alto - 1), np.clip(x, 0, ancho - 1)] += 1
        px, py = self.pixel(punto)
        self.densidad[py, px] += 1 / self.fps
        self.anterior = frame, punto
        self.salto = None

    def exportar(self, carpeta, cuadros_video):
        """Exportar las métricas de los intervalos con proyección válida."""
        estadisticas = resumir_movimiento(self, cuadros_video)
        (carpeta / 'estadisticas_individual.json').write_text(
            json.dumps(estadisticas, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        guardar_mapa_calor(self, carpeta, bool(estadisticas['permanencia_por_zona']))
