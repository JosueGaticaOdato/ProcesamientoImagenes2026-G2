"""Muestrea camisetas al inicio del intervalo y aprende perfiles de equipos. Usa OpenCV y NumPy junto con el detector de jugadores, filtros de cancha y UniformesVideo."""
import cv2
import numpy as np

from cancha.deteccion_piso import obtener_contorno_cancha
from deteccion.regiones_apariencia import recortar_camiseta
from equipos.uniformes import UniformesVideo, color_central
from identidad.seguimiento_jugadores import SeguimientoJugadores


def aprender_uniformes_video(cap, inicio, fps, total, *, detector, tamano, dispositivo, filtrar_jugador):
    """Muestrea ocho instantes de los primeros 2,5 segundos del intervalo."""
    colores = []
    for desplazamiento in np.rint(np.linspace(0, 2.5 * fps, 8)).astype(int):
        i = inicio + int(desplazamiento)
        if total > 0 and i >= total:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, frame = cap.read()
        if not ok:
            break
        resultado = detector.detectar(frame, conf=.35, imgsz=tamano,
                                      device=dispositivo, verbose=False)[0]
        cajas = resultado.boxes.xyxy.cpu().numpy()
        cancha = obtener_contorno_cancha(frame)
        for j, box in enumerate(cajas):
            if not filtrar_jugador(box, frame, cancha):
                continue
            if any(j != k and SeguimientoJugadores.iou(box, otra) > .16 for k, otra in enumerate(cajas)):
                continue
            camiseta = recortar_camiseta(frame, box)
            color = color_central(np.asarray(camiseta)) if camiseta is not None else None
            if color is not None:
                colores.append(color)
    return UniformesVideo.aprender(colores)
