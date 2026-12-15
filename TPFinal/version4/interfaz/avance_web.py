"""Envía vistas previas JPEG por la salida estándar del proceso de tracking."""

import base64
import json
from time import perf_counter

import cv2


class AvanceWeb:
    def __init__(self, tramo):
        self.tramo = tramo
        self.proxima = 0.

    def publicar(self, imagen, indice, estado):
        if perf_counter() < self.proxima and indice + 1 != self.tramo.total_objetivo:
            return
        escala = min(1., 840 / self.tramo.ancho)
        previa = cv2.resize(imagen, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode('.jpg', previa, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            datos = dict(frame=indice, total=self.tramo.total_objetivo,
                         segundo=self.tramo.segundo(indice), estado=estado,
                         jpeg=base64.b64encode(jpeg).decode('ascii'))
            print('AVANCE_WEB ' + json.dumps(datos, ensure_ascii=False), flush=True)
        self.proxima = perf_counter() + .55
