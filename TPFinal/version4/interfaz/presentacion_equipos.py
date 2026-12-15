"""Dibuja las cajas y rótulos de jugadores y equipos con OpenCV."""

import cv2

COLOR_SIN_EQUIPO = (160, 160, 160)
COLORES_BGR = ((255, 0, 0), (0, 0, 255), (0, 220, 220))
NOMBRES_EQUIPO = ('Equipo A', 'Equipo B', 'Posible arbitro')


def dibujar_jugador(imagen, box, jugador_id, equipo, confianza_yolo, dorsal=None, estado=None):
    """Muestra el equipo, el ID lógico, la confianza de detección y el dorsal disponible."""
    x1, y1, x2, y2 = map(int, box)
    color = COLOR_SIN_EQUIPO if equipo is None else COLORES_BGR[equipo]
    nombre_equipo = 'Equipo sin confirmar' if equipo is None else NOMBRES_EQUIPO[equipo]
    identidad = f'ID {jugador_id}' if jugador_id is not None else 'ID pendiente'
    detalle = estado or f'Det {confianza_yolo * 100:.1f}%'
    texto = f'{nombre_equipo} | {identidad} | {detalle}'
    if dorsal is not None:
        texto += f' | Dorsal {dorsal}'

    cv2.rectangle(imagen, (x1, y1), (x2, y2), color, 2)
    fuente = cv2.FONT_HERSHEY_SIMPLEX
    escala = .45
    (ancho, alto), base = cv2.getTextSize(texto, fuente, escala, 1)
    ancho += 10
    alto += base + 10
    pos_x = max(0, min(x1, imagen.shape[1] - ancho))
    pos_y = max(0, min(y1 - alto - 4 if y1 >= alto + 4 else y2 + 4, imagen.shape[0] - alto))
    cv2.rectangle(imagen, (pos_x, pos_y), (pos_x + ancho, pos_y + alto), color, -1)
    cv2.putText(imagen, texto, (pos_x + 5, pos_y + alto - base - 5),
                fuente, escala, (255, 255, 255), 1, cv2.LINE_AA)
