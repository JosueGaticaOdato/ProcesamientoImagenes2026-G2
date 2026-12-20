"""Pose auxiliar en recortes de la pista elegida y candidatos de recuperación."""

from pathlib import Path
import warnings

import cv2
import numpy as np
from ultralytics import YOLO

from deteccion.mascaras_pose import extraer_pose


PESOS_POSE = Path(__file__).resolve().parents[1] / 'modelos' / 'yolo11s-pose.pt'


def preparar_recorte(frame, deteccion, personas):
    """Incluye una banda lateral de piso y excluye intersecciones con terceros."""
    alto, ancho = frame.shape[:2]
    x1, y1, x2, y2 = map(int, np.clip(deteccion['box'], 0, (ancho, alto, ancho, alto)))
    h, w = y2 - y1, x2 - x1
    if h < 64 or w < 22:
        return None
    x, y = max(0, x1 - w // 4), max(0, y1 - h // 16)
    imagen = frame[y:min(alto, y2 + h // 16), x:min(ancho, x2 + w // 4)]
    libre = np.ones(imagen.shape[:2], np.uint8)
    for otra in personas:
        if otra is deteccion or np.allclose(otra['box'], deteccion['box'], atol=1):
            continue
        a, b, c, d = map(int, otra['box'])
        cv2.rectangle(libre, (a-x, b-y), (c-x, d-y), 0, -1)
    return imagen, libre, (x1-x, y1-y, x2-x, y2-y)


def elegir_pose(resultado, limites):
    """Evita usar el esqueleto de un compañero incluido en el mismo recorte."""
    if resultado.keypoints is None or not len(resultado.boxes):
        return None
    cajas = resultado.boxes.xyxy.cpu().numpy()
    objetivo = np.asarray(limites)
    lados = np.maximum(0, np.minimum(cajas[:, 2:], objetivo[2:]) - np.maximum(cajas[:, :2], objetivo[:2]))
    inter = np.prod(lados, axis=1)
    union = np.prod(cajas[:, 2:] - cajas[:, :2], axis=1) + np.prod(objetivo[2:] - objetivo[:2]) - inter
    iou = inter / np.maximum(1., union)
    indice = int(np.argmax(iou))
    if iou[indice] < .48 or (len(iou) > 1 and iou[indice] - np.sort(iou)[-2] < .12):
        return None
    puntos = resultado.keypoints.data[indice].cpu().numpy().astype(np.float32)
    if puntos.shape != (17, 3) or not np.isfinite(puntos).all():
        return None
    puntos[:, :2] -= objetivo[:2]
    fuera = ((puntos[:, :2] < 0) | (puntos[:, :2] >= objetivo[2:] - objetivo[:2])).any(axis=1)
    puntos[fuera, 2] = 0.
    return puntos


class PoseIndividual:
    def __init__(self, dispositivo):
        self.dispositivo = dispositivo
        self.modelo = None
        try:
            if not PESOS_POSE.is_file():
                raise FileNotFoundError(PESOS_POSE)
            self.modelo = YOLO(str(PESOS_POSE), task='pose')
        except (ImportError, OSError, RuntimeError, ValueError, AttributeError, EOFError) as error:
            warnings.warn(f'Pose no disponible. Se conservan los descriptores clásicos: {error}')

    def candidatos(self, individual, detecciones, frame, turno_ocr):
        """En continuidad, sincroniza pose con OSNet, OCR y las vistas de galería."""
        seleccion = [d for d in detecciones if d['raw_id'] == individual.ultimo_raw]
        if any(individual.coincide_local(d['raw_id'], d['box'], frame) and individual.limpia(d)
               for d in seleccion) and individual.estado == 'visible':
            if (turno_ocr or frame % 3 == 0 or individual.racha_limpia < 6
                    or any(d.get('reid_frame') == frame for d in seleccion)):
                return seleccion
            return []
        cerca = (bool(individual.movimiento) and frame - individual.ultimo_frame <= individual.limite_cruce
                 and not (individual.hacia_fuera or individual.salida_probable))
        for d in detecciones:
            if d['raw_id'] < 0 or d['raw_id'] == individual.ultimo_raw or d['confianza'] < .25:
                continue
            if not individual.equipo_compatible(d) or not individual.limpia(d):
                continue
            if cerca and individual.kalman.distancia(d['box']) > 2.3:
                continue
            if not cerca and individual.reid_activo and d.get('reid_frame') != frame:
                continue
            seleccion.append(d)
        return seleccion

    def extraer(self, frame, personas, seleccion):
        if self.modelo is None:
            return
        lote = []
        for d in seleccion:
            recorte = preparar_recorte(frame, d, personas)
            if recorte is not None:
                lote.append((d, *recorte))
        for inicio in range(0, len(lote), 6):
            bloque = lote[inicio:inicio + 6]
            try:
                resultados = self.modelo.predict([r[1] for r in bloque], imgsz=256, device=self.dispositivo,
                                                 verbose=False, conf=.25, max_det=3)
            except (RuntimeError, ValueError, OSError, cv2.error) as error:
                warnings.warn(f'Pose desactivada para el resto del tramo: {error}')
                self.modelo = None
                return
            for (d, imagen, libre, limites), resultado in zip(bloque, resultados):
                puntos = elegir_pose(resultado, limites)
                if puntos is None:
                    continue
                d['pose'], perfil = extraer_pose(imagen, puntos, libre, limites)
                if perfil is not None:
                    d['perfil_torso'] = perfil
                # Rectificar sólo un torso despejado. Una vista lateral estrecha
                # usa el recorte OCR original para evitar deformar el número.
                if 'torso' in d['pose'] and not d.get('ocluido'):
                    torso = puntos[[5, 6, 12, 11], :2].copy()
                    if torso[0, 0] > torso[1, 0]:
                        torso = torso[[1, 0, 3, 2]]
                    if cv2.isContourConvex(torso) and cv2.contourArea(torso) >= 600:
                        torso += np.float32(limites[:2])
                        destino = np.float32([[0, 0], [63, 0], [63, 95], [0, 95]])
                        matriz = cv2.getPerspectiveTransform(torso, destino)
                        d['torso_pose'] = cv2.warpPerspective(imagen, matriz, (64, 96))
