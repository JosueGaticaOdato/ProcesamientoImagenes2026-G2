"""Dibuja cajas y rotulos de jugadores y equipos en la vista grupal. Usa OpenCV para representar anotaciones sobre cada cuadro."""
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
    """
    Dibuja el recuadro y muestra:
    equipo, ID, confianza YOLO,
    similitud SigLIP y HSV.
    """

    x1, y1, x2, y2 = map(int, box)

    color = COLOR_SIN_EQUIPO if equipo is None else COLORES[equipo]
    nombre_equipo = (
        "Sin identificar" if equipo is None
        else ("Posible arbitro" if equipo == 2 else f"Equipo {'A' if equipo == 0 else 'B'}")
    )

    texto_yolo = (
        f"{nombre_equipo} "
        f"| ID {jugador_id if jugador_id is not None else '--'} "
        f"| Det {confianza_yolo * 100:.1f}%"
    )
    if dorsal is not None:
        texto_yolo += f" | Dorsal {dorsal} OCR"
    if estado is not None:
        texto_yolo = f"{nombre_equipo} | ID {jugador_id if jugador_id is not None else '--'} | {estado}"

    texto_similitud = "Asociacion de identidad pendiente" if equipo is None else (
        f"SigLIP: {similitud_siglip * 100:.1f}% "
        f"| HSV: {similitud_hsv * 100:.1f}%"
    )
    if equipo is not None and uniformes_azul_blanco:
        texto_similitud = 'Asociacion por apariencia' if dorsal is None else 'Referencia por consenso OCR'
    if estado is not None:
        texto_similitud = 'Identidad en pausa' if equipo is None else 'Prediccion temporal, sin deteccion actual'

    # Dibujar recuadro
    cv2.rectangle(
        imagen,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    fuente = cv2.FONT_HERSHEY_SIMPLEX
    escala = 0.45
    grosor = 1

    (w1, h1), _ = cv2.getTextSize(
        texto_yolo,
        fuente,
        escala,
        grosor
    )

    (w2, h2), _ = cv2.getTextSize(
        texto_similitud,
        fuente,
        escala,
        grosor
    )

    ancho_texto = max(w1, w2) + 10
    alto_texto = h1 + h2 + 20

    # Mantener la etiqueta dentro de la imagen
    pos_x = max(
        0,
        min(x1, imagen.shape[1] - ancho_texto)
    )

    if y1 >= alto_texto + 4:
        pos_y = y1 - alto_texto - 4
    else:
        pos_y = min(
            imagen.shape[0] - alto_texto,
            y2 + 4
        )

    # Fondo de la etiqueta
    cv2.rectangle(
        imagen,
        (pos_x, pos_y),
        (
            pos_x + ancho_texto,
            pos_y + alto_texto
        ),
        color,
        -1
    )

    # Primera linea
    cv2.putText(
        imagen,
        texto_yolo,
        (pos_x + 5, pos_y + h1 + 5),
        fuente,
        escala,
        (255, 255, 255),
        grosor,
        cv2.LINE_AA
    )

    # Segunda linea
    cv2.putText(
        imagen,
        texto_similitud,
        (pos_x + 5, pos_y + h1 + h2 + 12),
        fuente,
        escala,
        (255, 255, 255),
        grosor,
        cv2.LINE_AA
    )
