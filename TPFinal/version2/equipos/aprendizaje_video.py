"""Muestrea camisetas al inicio del intervalo y aprende perfiles de equipos. Usa OpenCV y NumPy junto con el detector de jugadores, filtros de cancha y UniformesVideo."""
import cv2
import numpy as np

from cancha.deteccion_piso import obtener_contorno_cancha
from deteccion.regiones_apariencia import recortar_camiseta
from equipos.uniformes import UniformesVideo, color_central
from identidad.seguimiento_jugadores import SeguimientoJugadores

def aprender_uniformes_video(cap, inicio, fps, total, *, detector, tamano, dispositivo, filtrar_jugador, debug=False):
    """Muestrea ocho instantes de los primeros 2,5 segundos del intervalo."""
    colores = []
    for desplazamiento in np.rint(np.linspace(0, 2.5 * fps, 8)).astype(int):
        i = inicio + int(desplazamiento)
        if total > 0 and i >= total:
            if debug:
                print("[DEBUG] No hay más muestras dado que se alcanzó el final del video.")
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        if debug:
            print(f"[DEBUG] Video posicionado en el frame {i}.")
        ok, frame = cap.read()
        if not ok:
            if debug:
                print("[DEBUG] Abortando selección de muestras por no poder leer el frame actual.")
            break
        if debug:
            cv2.imwrite(f"frame_{i + 1}.jpg", frame)
        resultado = detector.detectar(frame, conf=.35, imgsz=tamano,
                                      device=dispositivo, verbose=False)[0]
        if debug:
            print(f"[DEBUG] YOLO detectó {len(resultado.boxes)} persona(s).")
        cajas = resultado.boxes.xyxy.cpu().numpy()
        cancha = obtener_contorno_cancha(frame)
        for j, box in enumerate(cajas):
            if debug:
                x1, y1, x2, y2 = map(int, box)
                cv2.imwrite(f"frame_{i + 1}_box_{j + 1}.jpg", frame[y1:y2, x1:x2])
            if not filtrar_jugador(box, frame, cancha):
                if debug:
                    print(f"[DEBUG] Detección {j + 1} descartada por no ser una persona, no estar en la cancha o no tener los pies en el piso.")
                continue
            if any(j != k and SeguimientoJugadores.iou(box, otra) > .16 for k, otra in enumerate(cajas)):
                if debug:
                    print(f"[DEBUG] Detección {j + 1} descartada por estar superpuesta a otra.")
                continue
            camiseta = recortar_camiseta(frame, box)
            color = color_central(np.asarray(camiseta)) if camiseta is not None else None
            if color is not None:
                colores.append(color)
            elif debug:
                print(f"[DEBUG] Detección {j + 1} descartada por no poder recortar la camiseta u obtener el color.")
    if debug:
        print(f"[DEBUG] Final del muestreo. Total: {len(colores)} muestras.")
    return UniformesVideo.aprender(colores)
