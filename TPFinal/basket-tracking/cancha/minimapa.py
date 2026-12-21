"""Calibración auxiliar del dibujo. No interviene en identidad ni mediciones."""
from bisect import bisect_right

import cv2
import numpy as np


class CalibracionMapa:
    # Proyectar siempre las mismas cuatro marcas permite interpolar entre
    # referencias de sectores distintos sin interpolar coeficientes de matrices.
    marcas = np.float32([[5.8, 5.05], [22.2, 5.05], [22.2, 9.95], [5.8, 9.95]])

    def __init__(self, perfil):
        self.resolucion = np.float32(perfil['resolucion'])
        self.marcador = perfil['marcador']
        self.tiempos = []
        self.vistas = []
        self.ultimo_corte = -np.inf
        for tiempo, sector, puntos in perfil['anclas']:
            metros = np.float32(perfil['sectores_m'][sector])
            matriz = cv2.getPerspectiveTransform(metros, np.float32(puntos))
            vista = cv2.perspectiveTransform(self.marcas[None], matriz)[0]
            self.tiempos.append(tiempo)
            self.vistas.append(vista)

    def en_paneo(self, segundo):
        return self.tiempos[0] <= segundo <= self.tiempos[-1]

    def matriz_en(self, segundo):
        i = bisect_right(self.tiempos, segundo + 1e-6) - 1
        if i < 0 or self.tiempos[i] + 1e-6 < self.ultimo_corte:
            return None
        vista = self.vistas[i]
        transcurrido = segundo - self.tiempos[i]
        if transcurrido > 1e-6:
            if i + 1 == len(self.tiempos):
                return None
            intervalo = self.tiempos[i + 1] - self.tiempos[i]
            if intervalo > 1.:
                return None
            vista = vista + (self.vistas[i + 1] - vista) * (transcurrido / intervalo)
        if not cv2.isContourConvex(vista) or cv2.contourArea(vista, oriented=True) <= 0:
            return None
        return cv2.getPerspectiveTransform(vista, self.marcas)

    def proyectar(self, segundo, box, forma, calibracion, anterior, dt):
        alto, ancho = forma[:2]
        pie = np.array([(box[0] + box[2]) / 2, box[3]])
        x, y = pie * self.resolucion / [ancho, alto]
        x1, y1, x2, y2 = self.marcador
        if box[3] >= alto - 2 or (x1 <= x <= x2 and y1 <= y <= y2):
            return None
        matriz = self.matriz_en(segundo)
        if matriz is None:
            # Extensión acotada de una homografía validada por RANSAC.
            if calibracion is None or calibracion.entorno is None or anterior is None or dt > .5:
                return None
            margen = cv2.pointPolygonTest(calibracion.region, tuple(pie), True)
            if margen < -.12 * ancho:
                return None
            matriz = calibracion.matriz
            x, y = pie
        u, v, w = matriz @ [x, y, 1.]
        if abs(w) < 1e-8:
            return None
        punto = np.array([u / w, v / w])
        if not (0 <= punto[0] <= 28 and 0 <= punto[1] <= 15):
            return None
        if anterior is not None and np.linalg.norm(punto - anterior) > .22 + 9 * dt:
            return None
        return punto
