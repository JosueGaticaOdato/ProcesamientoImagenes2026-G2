"""Escribe video anotado y datos reutilizables por el refinado y la web."""

import csv
import json
from pathlib import Path

import cv2

from identidad.filas_pistas import fila_pista


COLUMNAS_TRAYECTORIA = ('frame', 'segundo_video', 'id', 'id_bytetrack', 'confianza',
                       'solape_parcial', 'equipo_bloqueado', 'dorsal_consenso', 'dorsal_lectura',
                       'dorsal_verificado', 'equipo_observado', 'x1', 'y1', 'x2', 'y2')
COLUMNAS_PISTA = ('frame', 'id_bytetrack', 'confianza', 'equipo_observado', 'solape_parcial',
                  'dorsal_lectura', 'contradice_perfil_piernas', 'x1', 'y1', 'x2', 'y2')


class Exportacion:
    def __init__(self, salida, tramo):
        self.salida = Path(salida)
        self.carpeta = self.salida.with_suffix('')
        self.tramo = tramo
        self.writer = None
        self.primero = None
        self.ultimo = None
        self.diagnostico = []
        self.trayectorias = []
        self.pistas = []

    def abrir(self, indice):
        if self.writer is not None:
            return
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self.writer = cv2.VideoWriter(str(self.salida), cv2.VideoWriter_fourcc(*'mp4v'),
                                      self.tramo.fps, (self.tramo.ancho, self.tramo.alto))
        if not self.writer.isOpened():
            raise RuntimeError('No se pudo crear el video de salida.')
        self.primero = indice

    def escribir(self, imagen, indice):
        if indice % max(1, int(self.tramo.fps * 3)) == 0:
            cv2.imwrite(str(self.carpeta / f'frame_{indice:06d}.jpg'), imagen)
        self.writer.write(imagen)
        self.ultimo = imagen

    def cerrar(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None

    def registrar_pistas(self, indice, detecciones, rechazos_piernas):
        self.pistas.extend(fila_pista(indice, d['box'], d['raw_id'], d['confianza'],
                                      d['equipo'] if d['equipo_fuerte'] else None,
                                      d['ocluido'], d['dorsal_lectura'], d['raw_id'] in rechazos_piernas) for d in detecciones if d['raw_id'] >= 0)

    def registrar_trayectorias(self, indice, jugadores, detecciones):
        equipos = {d['raw_id']: d['equipo'] for d in detecciones}
        for j in jugadores:
            self.trayectorias.append(dict(
                frame=indice, segundo_video=self.tramo.segundo(indice), id=j['jugador_id'],
                id_bytetrack=j['raw_id'], confianza=j['confianza'], solape_parcial=j.get('ocluido', False),
                equipo_bloqueado=j['equipo'], dorsal_consenso=j.get('dorsal') or '',
                dorsal_lectura=j.get('dorsal_lectura') or '', dorsal_verificado=j.get('dorsal_verificado', False),
                equipo_observado=equipos.get(j['raw_id']),
                **dict(zip(('x1', 'y1', 'x2', 'y2'), map(float, j['box'])))))

    def finalizar(self, uniformes, resultado):
        self.cerrar()
        if self.ultimo is None:
            raise RuntimeError('No se exportaron cuadros. Revisá el tramo o la selección.')
        cv2.imwrite(str(self.carpeta / 'ultimo_frame.jpg'), self.ultimo)
        guardar_csv(self.carpeta / 'metricas.csv', self.diagnostico)
        guardar_csv(self.carpeta / 'trayectorias.csv', self.trayectorias, COLUMNAS_TRAYECTORIA)
        guardar_csv(self.carpeta / 'pistas_locales.csv', self.pistas, COLUMNAS_PISTA)
        guardar_json(self.carpeta / 'diagnostico.json', self.diagnostico)
        guardar_json(self.carpeta / 'resumen_tracking.json', dict(
            modo='individual' if resultado.individual else 'equipo' if resultado.por_equipo else 'todos',
            fps=self.tramo.fps, cuadro_inicial=self.tramo.primero,
            cuadros_procesados=len(self.diagnostico), cuadros_exportados=len(self.diagnostico) - self.primero,
            jugador_seleccionado=resultado.id_seleccionado, equipo_seleccionado=resultado.equipo,
            ids_logicos=len({fila['id'] for fila in self.trayectorias}),
            ids_locales=len({fila['id_bytetrack'] for fila in self.pistas}),
            recuperaciones=self.diagnostico[-1]['recuperaciones']))
        if uniformes is not None:
            centros = None if uniformes.centros is None else uniformes.centros.tolist()
            guardar_json(self.carpeta / 'uniformes.json', centros)
        if resultado.individual:
            recorrido = resultado.vista.recorrido
            cv2.imwrite(str(self.carpeta / 'recorrido_individual.png'), recorrido.lienzo)
            recorrido.exportar(self.carpeta, len(self.diagnostico) - self.primero)


def guardar_csv(ruta, filas, columnas=None):
    with ruta.open('w', newline='', encoding='utf-8') as archivo:
        registro = csv.DictWriter(archivo, fieldnames=columnas or list(filas[0]))
        registro.writeheader()
        registro.writerows(filas)


def guardar_json(ruta, datos):
    ruta.write_text(json.dumps(datos, ensure_ascii=False, indent=2), encoding='utf-8')
