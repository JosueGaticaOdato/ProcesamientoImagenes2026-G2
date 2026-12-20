"""Descriptores HSV y de textura ponderados por postura y fondo local."""

import cv2
import numpy as np
from equipos.verificacion_torso import perfil_torso


def fondo_local(bgr, libre, limites):
    """Estima colores de los laterales sin aprender de otras personas."""
    x1, y1, x2, y2 = limites
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    cuerpo = lab[y1:y2, x1:x2]
    similitud = np.zeros(cuerpo.shape[:2], np.float32)
    # Cada lado y cada nivel pueden tener pisos de distinto color.
    for desde, hasta in ((0, x1), (x2, bgr.shape[1])):
        for filas in np.array_split(np.arange(y2 - y1), 4):
            zona = np.s_[y1 + filas[0]:y1 + filas[-1] + 1, desde:hasta]
            muestra = lab[zona][libre[zona] > 0]
            if len(muestra) < 30:
                continue
            mediana = np.median(muestra, axis=0)
            if np.median(np.linalg.norm(muestra - mediana, axis=1)) > 24:
                continue
            error = (cuerpo[filas] - mediana) / [22., 12., 12.]
            afinidad = np.exp(-.5 * np.sum(error ** 2, axis=2))
            similitud[filas] = np.maximum(similitud[filas], afinidad)
    return cv2.GaussianBlur(similitud, (5, 5), 0)


def regiones(puntos, forma):
    """Genera máscaras anatómicas a partir de los 17 puntos COCO locales."""
    h, w = forma
    xy = np.rint(puntos[:, :2]).astype(np.int32)

    def confianza(*indices):
        return float(min(puntos[i, 2] for i in indices))

    def poligono(vertices):
        mascara = np.zeros(forma, np.uint8)
        cv2.fillConvexPoly(mascara, cv2.convexHull(np.int32(vertices)), 1)
        return mascara

    torso = confianza(5, 6, 11, 12)
    if torso >= .5:
        yield 'torso', poligono(xy[[5, 6, 12, 11]]), torso
    cabeza = confianza(0, 1, 2)
    if cabeza >= .55:
        mascara = np.zeros(forma, np.uint8)
        cv2.ellipse(mascara, tuple(xy[0]), (max(3, int(.055*h)), max(4, int(.075*h))), 0, 0, 360, 1, -1)
        yield 'cabeza', mascara, cabeza

    for lado, cadera, rodilla, tobillo in (('izq', 11, 13, 15), ('der', 12, 14, 16)):
        for nombre, a, b, inicio, fin, ancho in (
                ('short', cadera, rodilla, .04, .64, .095),
                ('media', rodilla, tobillo, .28, .92, .064)):
            calidad = confianza(a, b)
            if calidad < .52 or np.linalg.norm(xy[b] - xy[a]) < .06 * h:
                continue
            mascara = np.zeros(forma, np.uint8)
            tramo = xy[a] + np.array([[inicio], [fin]]) * (xy[b] - xy[a])
            cv2.line(mascara, tuple(np.int32(tramo[0])), tuple(np.int32(tramo[1])), 1, max(3, int(ancho*h)))
            yield nombre + '_' + lado, mascara, calidad
        calidad = confianza(tobillo)
        x, y = xy[tobillo]
        if calidad >= .60 and 0 < x < w and .5*h < y < .99*h:
            mascara = np.zeros(forma, np.uint8)
            cv2.ellipse(mascara, (int(x), int(y + .027*h)), (max(4, int(.064*h)), max(3, int(.033*h))),
                        0, 0, 360, 1, -1)
            yield 'zapatilla_' + lado, mascara, calidad


def extraer_pose(bgr, puntos, libre, limites):
    """Devuelve por región su histograma normalizado y la calidad de sus píxeles."""
    x1, y1, x2, y2 = limites
    cuerpo = bgr[y1:y2, x1:x2]
    visible = libre[y1:y2, x1:x2]
    fondo = fondo_local(bgr, libre, limites)
    hsv = cv2.cvtColor(cuerpo, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # Gradiente sobre V. La magnitud se agrupa para tolerar pequeñas rotaciones.
    textura = cv2.convertScaleAbs(cv2.Laplacian(v, cv2.CV_32F))
    canales = (h.astype(np.int32) * 12 // 180 * 4 + s // 64, v // 32, textura // 32)
    salida = {}
    perfil = None
    for nombre, mascara, calidad in regiones(puntos, v.shape):
        cantidad = int(mascara.sum())
        if cantidad < 24:
            continue
        activo = (mascara > 0) & (visible > 0)
        if activo.sum() < .55 * cantidad:
            continue
        centro = cv2.distanceTransform(mascara, cv2.DIST_L2, 3)
        centro = centro[activo] / max(1., float(centro.max()))
        if nombre == 'torso' and calidad >= .6:
            # Medir antes de suprimir el fondo para no sesgar el color de la tela.
            perfil = perfil_torso(cuerpo[activo][centro >= .30], 'pose')
        # Mantener parte del peso central aunque la prenda tenga el color del piso.
        pesos = (.25 + .75 * centro) * (1. - fondo[activo] * (.95 - .45 * centro))
        soporte = float(pesos.sum())
        if soporte < max(12., .19 * cantidad):
            continue
        bloques = [peso * np.bincount(canal[activo], weights=pesos, minlength=bins)
                   for canal, bins, peso in zip(canales, (48, 8, 8), (.50, .30, .20))]
        # Raíz del histograma para comparar por coeficiente de Bhattacharyya.
        vector = np.sqrt(np.concatenate(bloques) / soporte).astype(np.float32)
        salida[nombre] = (vector, calidad * min(1., soporte / (.50 * cantidad)))
    return salida, perfil
