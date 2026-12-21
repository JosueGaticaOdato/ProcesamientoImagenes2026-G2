"""Calcula y actualiza la transformacion entre imagen y cancha. Usa OpenCV para homografias, flujo optico, ORB y RANSAC; NumPy maneja puntos y matrices."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CalibracionCancha:
    matriz: np.ndarray
    region: np.ndarray
    entorno: np.ndarray | None = None


class ProyeccionCancha:
    ancho = 28.
    alto = 15.
    zonas = {
        'completa': (0., 0., 28., 15.),
        'izquierda': (0., 0., 14., 15.),
        'derecha': (14., 0., 28., 15.),
        'entre pinturas': (5.8, 5.05, 22.2, 9.95),
        'pintura izquierda': (0., 5.05, 5.8, 9.95),
        'pintura derecha': (22.2, 5.05, 28., 9.95),
    }

    def __init__(self, excluir_inferior=0.):
        self.orb = cv2.ORB_create(nfeatures=1500, fastThreshold=8)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.excluir_inferior = excluir_inferior
        self.invalidar()

    def invalidar(self):
        self.vistas_piso = []
        self.homografia = None
        self.referencia = None
        self.flujo_reciente = None

    def calibracion_manual(self):
        if self.homografia is None:
            return None
        return CalibracionCancha(self.homografia, self.poligono)

    def mascara_piso(self, gris, cajas, poligono=None):
        mascara = np.full(gris.shape, 255 if poligono is None else 0, np.uint8)
        if poligono is not None:
            cv2.fillConvexPoly(mascara, np.round(poligono).astype(np.int32), 255)
        for x1, y1, x2, y2 in cajas:
            cv2.rectangle(mascara, (int(x1)-8, int(y1)-8),
                          (int(x2)+8, int(y2)+8), 0, -1)
        if self.excluir_inferior:
            mascara[round(gris.shape[0] * (1 - self.excluir_inferior)):] = 0
        return mascara

    @staticmethod
    def esquinas_distribuidas(gris, mascara):
        """Reservar puntos en distintas zonas, incluso si otras tienen mas contraste."""
        puntos = []
        x, y, ancho, alto = cv2.boundingRect(mascara)
        filas = np.linspace(y, y + alto, 5, dtype=int)
        columnas = np.linspace(x, x + ancho, 5, dtype=int)
        for y1, y2 in zip(filas, filas[1:]):
            for x1, x2 in zip(columnas, columnas[1:]):
                if min(x2 - x1, y2 - y1) < 5:
                    continue
                segmento = np.s_[y1:y2, x1:x2]
                esquinas = cv2.goodFeaturesToTrack(gris[segmento], 32, .01, 12,
                                                   mask=mascara[segmento])
                if esquinas is not None:
                    esquinas += np.float32([x1, y1])
                    puntos.append(esquinas)
        return np.concatenate(puntos) if puntos else None

    def calibrar(self, frame, puntos, cajas, sector):
        """Relaciona cuatro puntos de imagen con un sector conocido de la cancha."""
        origen = np.asarray(puntos, dtype=np.float32)
        if (origen.shape != (4, 2) or not cv2.isContourConvex(origen)
                or cv2.contourArea(origen, oriented=True) < frame.shape[0] * frame.shape[1] * .02):
            return False
        izquierda, arriba, derecha, abajo = self.zonas[sector]
        destino = np.float32([[izquierda, arriba], [derecha, arriba],
                             [derecha, abajo], [izquierda, abajo]])
        self.homografia = cv2.getPerspectiveTransform(origen, destino)
        self.poligono = origen
        self.soporte = origen
        if sector.startswith('pintura'):
            # La pintura da los anclajes. Buscar tambien marcas del piso cercano
            # para obtener correspondencias separadas fuera del area uniforme.
            x1, x2 = (0., 14.) if izquierda == 0. else (14., self.ancho)
            zona = np.float32([[[x1, 0.], [x2, 0.], [x2, self.alto], [x1, self.alto]]])
            soporte = cv2.perspectiveTransform(zona, np.linalg.inv(self.homografia))[0]
            if (np.isfinite(soporte).all() and cv2.isContourConvex(soporte)
                    and cv2.contourArea(soporte, oriented=True) > cv2.contourArea(origen)):
                self.soporte = soporte
        self.gris_referencia = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.vistas_piso = []
        mascara = self.mascara_piso(self.gris_referencia, cajas, self.soporte)
        self.referencia = self.orb.detectAndCompute(self.gris_referencia, mascara)
        self.puntos_flujo = self.esquinas_distribuidas(self.gris_referencia, mascara)
        self.flujo_reciente = None
        self.cuadros_desde_anclaje = 0
        centro = self.soporte.mean(axis=0)
        # Priorizar la vecindad del piso calibrado sobre las gradas o la grafica.
        self.busqueda = centro + 2.0 * (self.soporte - centro)
        return True

    def actualizar(self, frame, cajas):
        """Propaga la referencia con flujo óptico y recurre a ORB si falla."""
        if self.referencia is None:
            return None
        gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mascara = self.mascara_piso(gris, cajas, self.busqueda)
        if self.flujo_reciente is not None and self.cuadros_desde_anclaje < 24:
            gris_previo, previos, anclas = self.flujo_reciente
            resultado = self.calibrar_flujo(gris_previo, previos, anclas, gris, mascara)
            if resultado is not None:
                self.cuadros_desde_anclaje += 1
                return resultado
        self.flujo_reciente = None
        self.cuadros_desde_anclaje = 0
        resultado = self.calibrar_flujo(self.gris_referencia, self.puntos_flujo,
                                        self.puntos_flujo, gris, mascara)
        if resultado is not None:
            return resultado
        puntos, descriptores = self.orb.detectAndCompute(gris, mascara)
        if descriptores is None:
            return None
        puntos_xy = np.float32([p.pt for p in puntos])
        ref_puntos, ref_descriptores = self.referencia
        ancla_original = (np.float32([p.pt for p in ref_puntos]), ref_descriptores)
        referencias = [ancla_original, *reversed(self.vistas_piso)]
        if len(self.vistas_piso) >= 2:
            referencias.append(self.mosaico_piso(referencias))
        for anclas, descriptores_ancla in referencias:
            if descriptores_ancla is None:
                continue
            resultado = self.calibrar_descriptores(anclas, descriptores_ancla, descriptores, puntos_xy, gris)
            if resultado is not None:
                transformacion = np.linalg.solve(self.homografia, resultado.matriz)
                piso_canonico = cv2.perspectiveTransform(puntos_xy[None], transformacion)[0]
                if np.isfinite(piso_canonico).all():
                    self.vistas_piso.append((piso_canonico, descriptores))
                    del self.vistas_piso[:-4]
                return resultado
        return None

    @staticmethod
    def mosaico_piso(referencias):
        """Une vistas registradas en el plano común y limita duplicados locales."""
        celdas = {}
        for puntos, descriptores in referencias:
            if descriptores is None:
                continue
            for punto, descriptor in zip(puntos, descriptores):
                celda = tuple(np.floor(punto / 5).astype(int))
                celdas.setdefault(celda, (punto, descriptor))
        if not celdas:
            return None, None
        puntos, descriptores = zip(*celdas.values())
        return np.asarray(puntos, dtype=np.float32), np.asarray(descriptores, dtype=np.uint8)

    def calibrar_descriptores(self, anclas, ref_descriptores, descriptores, puntos, gris):
        pares = self.matcher.knnMatch(ref_descriptores, descriptores, k=2)
        mejores = {}
        for par in pares:
            if len(par) == 2 and par[0].distance < .72 * par[1].distance:
                m = par[0]
                if m.trainIdx not in mejores or m.distance < mejores[m.trainIdx].distance:
                    mejores[m.trainIdx] = m
        if len(mejores) < 18:
            return None
        origen = np.float32([anclas[m.queryIdx] for m in mejores.values()])
        destino = np.float32([puntos[m.trainIdx] for m in mejores.values()])
        return self.registrar_correspondencias(origen, destino, gris)

    def calibrar_flujo(self, gris_previo, previos, anclas, gris, mascara):
        if previos is None or len(previos) < 18:
            return None
        opciones = dict(winSize=(41, 41), maxLevel=3)
        puntos, estado, _ = cv2.calcOpticalFlowPyrLK(
            gris_previo, gris, previos, None, **opciones)
        if puntos is None or estado is None:
            return None
        encontrados = estado.ravel() == 1
        anterior = previos[encontrados]
        origen = anclas[encontrados, 0]
        puntos = puntos[encontrados]
        if len(puntos) < 18:
            return None
        vuelta, estado, _ = cv2.calcOpticalFlowPyrLK(
            gris, gris_previo, puntos, None, **opciones)
        if vuelta is None or estado is None:
            return None
        destino = puntos[:, 0]
        validos = (estado.ravel() == 1) & (np.linalg.norm(vuelta[:, 0] - anterior[:, 0], axis=1) <= 1.5)
        x, y = np.rint(destino).astype(int).T
        dentro = validos & (x >= 0) & (x < gris.shape[1]) & (y >= 0) & (y < gris.shape[0])
        dentro[dentro] = mascara[y[dentro], x[dentro]] != 0
        return self.registrar_correspondencias(origen[dentro], destino[dentro], gris)

    def registrar_correspondencias(self, origen, destino, gris):
        resultado = self.estimar(origen, destino)
        if resultado is None:
            return None
        calibracion, inliers = resultado
        self.flujo_reciente = gris, destino[inliers, None, :], origen[inliers, None, :]
        return calibracion

    def estimar(self, origen, destino):
        if len(origen) < 18:
            return None
        matriz, mascara = cv2.findHomography(origen, destino, cv2.RANSAC, 2.5)
        if matriz is None or mascara is None or not np.isfinite(matriz).all():
            return None
        inliers = mascara.ravel().astype(bool)
        cantidad = int(inliers.sum())
        consenso = float(inliers.mean())
        if cantidad < 15:
            return None
        cobertura = cv2.contourArea(cv2.convexHull(origen[inliers]))
        area_anclajes = cv2.contourArea(self.poligono)
        soporte_visible = min(cv2.contourArea(self.soporte), self.gris_referencia.size)
        consenso_distribuido = cantidad >= 45 and consenso >= .45 and cobertura >= .15 * soporte_visible
        if cobertura < .18 * area_anclajes or (consenso < .55 and not consenso_distribuido):
            return None
        region = cv2.perspectiveTransform(self.poligono[None], matriz)[0]
        area = cv2.contourArea(region, oriented=True)
        if (not np.isfinite(region).all() or not cv2.isContourConvex(region)
                or not .35 <= area / area_anclajes <= 3):
            return None
        try:
            imagen_a_cancha = self.homografia @ np.linalg.inv(matriz)
            hull = cv2.convexHull(destino[inliers])
            entorno = cv2.perspectiveTransform(self.soporte[None], matriz)[0]
            calibracion = CalibracionCancha(imagen_a_cancha, hull, entorno)
            return calibracion, inliers
        except np.linalg.LinAlgError:
            return None

    def proyectar(self, box, forma, calibracion):
        return self.diagnosticar(box, forma, calibracion)[0]

    def diagnosticar(self, box, forma, calibracion):
        if calibracion is None:
            return None, 'Sin calibracion valida'
        if box[3] >= forma[0] * (1 - self.excluir_inferior) - 2:
            return None, 'Punto de apoyo tapado o recortado'
        pie = (float((box[0] + box[2]) / 2), float(box[3]))
        x, y, w = calibracion.matriz @ [*pie, 1.]
        if abs(w) < 1e-8:
            return None, 'Proyeccion degenerada'
        x, y = x / w, y / w
        if not (0 <= x <= self.ancho and 0 <= y <= self.alto):
            return None, 'Fuera de la cancha'
        punto = np.array([x, y])
        if cv2.pointPolygonTest(calibracion.region, pie, True) >= -8:
            return punto, ''
        if calibracion.entorno is not None and cv2.pointPolygonTest(calibracion.entorno, pie, False) >= 0:
            region_m = cv2.perspectiveTransform(
                calibracion.region.reshape(1, -1, 2), calibracion.matriz)[0]
            if np.isfinite(region_m).all() and cv2.pointPolygonTest(region_m, (x, y), True) >= -1.75:
                return punto, 'Apoyo junto al borde de la zona calibrada'
        return None, 'Fuera de la zona calibrada'
