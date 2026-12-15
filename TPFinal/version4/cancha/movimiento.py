"""Estima transformaciones entre cuadros para compensar paneo, zoom y cortes. Usa OpenCV para caracteristicas ORB y estimacion RANSAC; NumPy transforma cajas y puntos."""
import cv2
import numpy as np


def trasladar_caja(caja, matriz):
    x1, y1, x2, y2 = caja
    esquinas = np.array([[x1, y1, 1], [x2, y1, 1],
                         [x2, y2, 1], [x1, y2, 1]]) @ matriz.T
    return np.r_[esquinas.min(axis=0), esquinas.max(axis=0)]


def centro_predicho(observaciones, frame, horizonte=4):
    """Estimar velocidad con hasta cinco observaciones en el mismo marco de cámara."""
    muestras = list(observaciones)[-5:]
    tiempos = [i for i, _ in muestras]
    centros = [(caja[:2] + caja[2:]) / 2 for _, caja in muestras]
    ultimo = centros[-1]
    velocidades = [(centros[j] - centros[i]) / (tiempos[j] - tiempos[i])
                   for j in range(1, len(muestras)) for i in range(j)
                   if tiempos[j] > tiempos[i]]
    if not velocidades:
        return ultimo
    velocidad = np.median(velocidades, axis=0)
    altura = max(1., float(np.median([c[3] - c[1] for _, c in muestras])))
    rapidez = np.linalg.norm(velocidad)
    if rapidez > .35 * altura:
        velocidad *= (.35 * altura) / rapidez
    return ultimo + velocidad * min(horizonte, max(0, frame - tiempos[-1]))


class MovimientoCamara:
    def __init__(self, detectar_cortes=False):
        self.orb = cv2.ORB_create(nfeatures=400, edgeThreshold=12)
        self.anterior = None
        self.detectar_cortes = detectar_cortes
        self.gris_anterior = None
        self.corte = False

    def actualizar(self, frame):
        alto, ancho = frame.shape[:2]
        mini = cv2.resize(frame, (480, max(1, round(alto * 480 / ancho))))
        gris = cv2.cvtColor(mini, cv2.COLOR_BGR2GRAY)
        if self.detectar_cortes:
            self.corte = (self.gris_anterior is not None
                          and cv2.mean(cv2.absdiff(gris, self.gris_anterior))[0] > 35.)
            self.gris_anterior = gris
        mascara = np.zeros_like(gris)
        # Gradas y publicidad: menos jugadores moviendose independientemente.
        mascara[:int(gris.shape[0] * .48)] = 255
        puntos, descriptores = self.orb.detectAndCompute(gris, mascara)
        anterior = self.anterior
        self.anterior = (puntos, descriptores)
        if anterior is None or anterior[1] is None or descriptores is None:
            return None
        vecinos = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(anterior[1], descriptores, k=2)
        buenos = [par[0] for par in vecinos if len(par) == 2 and par[0].distance < .75 * par[1].distance]
        if len(buenos) < 12:
            return None
        origen = np.float32([anterior[0][m.queryIdx].pt for m in buenos])
        destino = np.float32([puntos[m.trainIdx].pt for m in buenos])
        matriz, inliers = cv2.estimateAffinePartial2D(origen, destino, method=cv2.RANSAC,
                                                     ransacReprojThreshold=2.0)
        if matriz is None or int(inliers.sum()) < 10 or float(inliers.mean()) < .40:
            return None
        escala = float(np.hypot(matriz[0, 0], matriz[1, 0]))
        if not .85 <= escala <= 1.18 or np.linalg.norm(matriz[:, 2]) > 120:
            return None
        matriz[:, 2] *= ancho / 480
        self.corte = False
        return matriz
