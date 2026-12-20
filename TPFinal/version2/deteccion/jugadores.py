"""Detecta personas y obtiene pistas locales entre cuadros. Usa YOLO de Ultralytics y sus trackers BoT-SORT o ByteTrack; OpenCV y NumPy apoyan el filtrado geometrico."""
import cv2
from ultralytics import YOLO

from cancha.deteccion_piso import pies_sobre_piso
from equipos.uniformes_partido import clasificar_uniforme_azul_blanco
from deteccion.regiones_apariencia import recortar_camiseta


class DetectorJugadores:
    """Conserva YOLO y el estado del tracker local entre cuadros consecutivos."""

    def __init__(self, pesos):
        self.modelo = YOLO(pesos)

    def detectar(self, frame, **opciones):
        return self.modelo.predict(frame, classes=[0], **opciones)

    def seguir(self, frame, *, confianza, tamano, tracker):
        return self.modelo.track(frame, persist=True, classes=[0], conf=confianza,
                                 imgsz=tamano, tracker=tracker, verbose=False)


def posible_jugador(box, frame, cancha=None, *, uniformes_azul_blanco=False):
    return motivo_rechazo_cancha(box, frame, cancha, uniformes_azul_blanco=uniformes_azul_blanco) is None


def motivo_rechazo_cancha(box, frame, cancha=None, *, uniformes_azul_blanco=False):
    """
    Filtra personas muy pequeñas o alejadas
    de la zona aproximada de juego.
    """

    x1, y1, x2, y2 = map(float, box)

    alto, ancho = frame.shape[:2]

    altura_persona = y2 - y1
    centro_x = (x1 + x2) / 2

    if altura_persona < 45:
        return 'altura'

    if centro_x < ancho * 0.02:
        return 'borde_imagen'

    if centro_x > ancho * 0.98:
        return 'borde_imagen'

    if y2 < alto * 0.35:
        return 'tribuna'

    if cancha is not None and cv2.pointPolygonTest(cancha, (centro_x, y2), True) < ancho * .006:
        return 'contorno'
    if cancha is not None and not pies_sobre_piso(frame, box):
        # Los arbitros pueden estar en el pasillo junto a la linea lateral.
        camiseta = recortar_camiseta(frame, box)
        uniforme = (clasificar_uniforme_azul_blanco(camiseta, devolver_confianza=True)
                    if uniformes_azul_blanco and camiseta is not None else (None, False))
        if uniforme != (2, True):
            return 'piso'

    return None


def distancia_al_contorno(box, cancha):
    """Distancia firmada del apoyo estimado. Positiva dentro de la cancha."""
    x1, _, x2, y2 = map(float, box)
    return cv2.pointPolygonTest(cancha, ((x1 + x2) / 2, y2), True)
