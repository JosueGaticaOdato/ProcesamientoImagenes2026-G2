"""Guarda la primera pasada anotada y una línea JSON por cuadro."""

import json

import cv2


class ExportacionDepuracion:
    def __init__(self, carpeta, tramo):
        self.carpeta = carpeta
        self.tramo = tramo
        self.writer = None
        self.archivo = None

    def escribir(self, imagen, registro):
        if self.writer is None:
            ruta = self.carpeta / 'video_depuracion.mp4'
            self.writer = cv2.VideoWriter(str(ruta), cv2.VideoWriter_fourcc(*'mp4v'),
                                          self.tramo.fps, (self.tramo.ancho, self.tramo.alto))
            if not self.writer.isOpened():
                raise RuntimeError('No se pudo crear el video de diagnóstico.')
            self.archivo = (self.carpeta / 'reaparicion.jsonl').open('w', encoding='utf-8')
        self.writer.write(imagen)
        self.archivo.write(json.dumps(registro, ensure_ascii=False) + '\n')

    def cerrar(self):
        if self.writer is not None:
            self.writer.release()
        if self.archivo is not None:
            self.archivo.close()
