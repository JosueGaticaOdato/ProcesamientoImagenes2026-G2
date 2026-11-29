"""Rótulos y recuadros para la vista de todos los jugadores."""
import cv2

COLOR_SIN_EQUIPO = (160, 160, 160)

# Colores de los recuadros (BGR)
COLORES = [
    (255, 0, 0),  # Equipo A: azul
    (0, 0, 255),  # Equipo B: rojo
    (0, 220, 220) # Posibles arbitros: amarillo
]


def dibujar_jugador(
    imagen,
    box,
    jugador_id,
    equipo,
    confianza_yolo,
    similitud_siglip,
    similitud_hsv,
    dorsal=None,
    estado=None,
    *, uniformes_azul_blanco=False
):
    x1, y1, x2, y2 = map(int, box)

    color = COLOR_SIN_EQUIPO if equipo is None else COLORES[equipo]
    cv2.rectangle(imagen, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
