"""Muestrea camisetas al comienzo del tramo para aprender perfiles de equipos."""

import cv2
import numpy as np

from cancha.deteccion_piso import obtener_contorno_cancha
from deteccion.mascara_apariencia import estimar_fondo_hsv
from deteccion.regiones_apariencia import recortar_camiseta
from equipos.uniformes import UniformesVideo, color_central
from identidad.seguimiento_jugadores import SeguimientoJugadores


def aprender_uniformes_video(cap, tramo, *, detector, tamano, dispositivo, filtrar_jugador):
    """Distribuye hasta ocho muestras dentro de los primeros 2,5 segundos."""
    colores = []
    ventana = int(2.5 * tramo.fps)
    if tramo.total_objetivo:
        ventana = min(ventana, tramo.total_objetivo - 1)
    for desplazamiento in np.unique(np.rint(np.linspace(0, ventana, 8)).astype(int)):
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, tramo.primero + int(desplazamiento)):
            break
        ok, frame = cap.read()
        if not ok:
            break
        cancha = obtener_contorno_cancha(frame)
        resultado = detector.detectar(frame, conf=.35, imgsz=tamano, device=dispositivo, verbose=False)[0]
        if resultado.boxes is None:
            continue
        cajas = resultado.boxes.xyxy.cpu().numpy()
        for j, box in enumerate(cajas):
            if not filtrar_jugador(box, frame, cancha):
                continue
            if any(j != k and SeguimientoJugadores.iou(box, otra) > .16 for k, otra in enumerate(cajas)):
                continue
            camiseta = recortar_camiseta(frame, box)
            color = color_central(camiseta, fondo=estimar_fondo_hsv(frame, box, cancha))
            if color is not None:
                colores.append(color)
    return UniformesVideo.aprender(colores)
