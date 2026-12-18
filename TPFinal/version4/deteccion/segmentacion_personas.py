"""Asocia las mascaras de instancia de YOLO a las cajas del tracker."""

import numpy as np
from ultralytics import YOLO


class SegmentadorPersonas:
    """Aporta mascaras sin cambiar las detecciones ni los IDs de BoT-SORT."""

    def __init__(self, pesos, tamano, dispositivo):
        self.modelo = YOLO(str(pesos))
        self.tamano = tamano
        self.dispositivo = dispositivo

    def obtener(self, frame, cajas):
        resultado = self.modelo.predict(frame, classes=[0], conf=.25, imgsz=self.tamano,
                                        device=self.dispositivo, retina_masks=True, verbose=False)[0]
        if resultado.masks is None or len(resultado.boxes) == 0:
            return {}, set()
        return alinear_mascaras(cajas, resultado.boxes.xyxy.cpu().numpy(),
                                resultado.masks.data.cpu().numpy())


def iou_entre_cajas(cajas, segmentos):
    inicio = np.maximum(cajas[:, None, :2], segmentos[None, :, :2])
    fin = np.minimum(cajas[:, None, 2:], segmentos[None, :, 2:])
    interseccion = np.maximum(fin - inicio, 0).prod(axis=2)
    areas = (cajas[:, 2:] - cajas[:, :2]).prod(axis=1)
    areas_segmentadas = (segmentos[:, 2:] - segmentos[:, :2]).prod(axis=1)
    return interseccion / np.maximum(areas[:, None] + areas_segmentadas - interseccion, 1.)


def margen_sobre_la_siguiente(puntajes, mejor):
    return puntajes[mejor] - np.max(np.delete(puntajes, mejor), initial=0.)


def alinear_mascaras(cajas, segmentos, mascaras):
    """Exige coincidencia mutua y comprueba que el primer plano no incluya otra instancia."""
    if not len(cajas) or not len(segmentos):
        return {}, set()
    ious = iou_entre_cajas(cajas, segmentos)
    propuestas = ious.argmax(axis=1)
    propietarios = ious.argmax(axis=0)
    alineadas, ambiguas = {}, set()
    alto, ancho = mascaras.shape[1:]
    for indice, propuesta in enumerate(propuestas):
        if ious[indice, propuesta] < .50:
            continue
        if (propietarios[propuesta] != indice or margen_sobre_la_siguiente(ious[indice], propuesta) < .08
                or margen_sobre_la_siguiente(ious[:, propuesta], indice) < .08):
            ambiguas.add(indice)
            continue
        x1, y1, x2, y2 = cajas[indice].astype(int)
        region = np.s_[max(0, y1):min(alto, y2), max(0, x1):min(ancho, x2)]
        propia = mascaras[propuesta][region] > 0
        if propia.size == 0 or propia.mean() < .18:
            continue
        rivales = [j for j in np.flatnonzero(ious[indice] > 0) if j != propuesta]
        if rivales:
            ajena = np.any(mascaras[rivales, region[0], region[1]] > 0, axis=0)
            if np.count_nonzero(propia & ajena) > .12 * np.count_nonzero(propia):
                ambiguas.add(indice)
                continue
            if np.any(propia & ajena):
                limpia = mascaras[propuesta].copy()
                limpia[region] = propia & ~ajena
                alineadas[indice] = limpia
                continue
        alineadas[indice] = mascaras[propuesta]
    return alineadas, ambiguas
