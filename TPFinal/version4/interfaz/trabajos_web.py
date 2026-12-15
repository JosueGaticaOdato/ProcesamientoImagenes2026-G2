"""Ejecuta una corrida web en un proceso separado y publica su estado."""
from contextlib import closing
import json
import os
import re
import shutil
import subprocess
import sys
from threading import Lock
from uuid import uuid4

import cv2

from interfaz.archivos_web import PROYECTO, RESULTADOS, VIDEOS, ruta_resultado
from video.configuracion import VERSION
from video.lectura import abrir_video


ERROR_ESPACIO = 'No hay espacio suficiente en el disco para guardar el análisis.'


class Aplicacion:
    def __init__(self, carpeta):
        self.carpeta = carpeta
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self.entradas = {}
        self.trabajos = {}
        self.bloqueo = Lock()
        for video in sorted((*PROYECTO.iterdir(), *VERSION.iterdir()), key=lambda p: (
                p.name != 'videorecortado2.mp4', p.name != 'un_minuto.mp4', p.name.casefold())):
            if video.is_file() and video.suffix.lower() in VIDEOS:
                self.entradas[uuid4().hex] = (video, video.name)

    def procesar(self, id_trabajo, ruta, inicio, duracion, punto, ocr, nombre, modo_analisis,
                 usar_reid, azul_blanco, calibracion, camara_fija, depurar=False):
        trabajo = self.trabajos[id_trabajo]
        carpeta = self.carpeta / id_trabajo
        salida = carpeta / 'video.mp4'
        try:
            if shutil.disk_usage(self.carpeta).free == 0:
                raise RuntimeError(ERROR_ESPACIO)
            carpeta.mkdir()
            orden = [sys.executable, '-u', str(VERSION / 'main.py'), '--video', str(ruta),
                     '--inicio', str(inicio), '--segundos', str(duracion), '--avance-web',
                     '--salida', str(salida), '--verificar-dorsales' if ocr else '--sin-ocr']
            if modo_analisis == 'individual':
                orden.extend(['--individual', '--nombre-jugador', nombre])
            elif modo_analisis == 'equipo':
                orden.append('--equipo')
            if depurar:
                orden.append('--depurar-reaparicion')
            if not usar_reid:
                orden.append('--sin-reid')
            if azul_blanco:
                orden.append('--uniformes-azul-blanco')
            if camara_fija:
                orden.append('--camara-fija')
            if calibracion is not None:
                ruta_calibracion = carpeta / 'calibracion.json'
                ruta_calibracion.write_text(json.dumps(calibracion), encoding='utf-8')
                orden.extend(['--calibracion', str(ruta_calibracion)])
            if punto is not None:
                orden.extend(['--seleccion', *map(str, punto)])
            if (modo_analisis == 'individual' and usar_reid
                    and (VERSION / 'modelos/osnet_x025_msmt17.pth').is_file()):
                orden.append('--cruces-largos')
            ambiente = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '3'))
            with (carpeta / 'proceso.log').open('w', encoding='utf-8') as log, subprocess.Popen(
                orden, cwd=VERSION, env=ambiente, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace',
            ) as proceso:
                log.write(json.dumps(dict(video=ruta.name, inicio=inicio, duracion=duracion,
                                          punto=punto, modo=modo_analisis, ocr=ocr, osnet=usar_reid,
                                          azul_blanco=azul_blanco, calibracion=calibracion is not None,
                                          camara_fija=camara_fija, depurar_reaparicion=depurar),
                           ensure_ascii=False) + '\n')
                log.flush()
                with closing(proceso.stdout) as lineas:
                    for linea in lineas:
                        if linea.startswith('AVANCE_WEB '):
                            previa = json.loads(linea.removeprefix('AVANCE_WEB '))
                            mensaje = {'individual': 'Siguiendo al jugador…',
                                       'equipo': 'Siguiendo a todos los jugadores del equipo…',
                                       'todos': 'Siguiendo a todos los jugadores…'}[modo_analisis]
                            trabajo.update(previa=previa, mensaje=mensaje)
                            if previa['total']:
                                trabajo['progreso'] = min(82, round(82 * (previa['frame'] + 1) / previa['total']))
                            continue
                        log.write(linea)
                        avance = re.search(r'Frames procesados: (\d+) / (\d+)', linea)
                        if avance and int(avance[2]):
                            trabajo['progreso'] = min(82, round(82 * int(avance[1]) / int(avance[2])))
                        if 'Revisando reapariciones' in linea:
                            trabajo.update(progreso=85, mensaje='Refinando el seguimiento…')
                        if '[Errno 28]' in linea or 'No space left on device' in linea:
                            trabajo['detalle'] = ERROR_ESPACIO
                        elif trabajo.get('detalle') != ERROR_ESPACIO:
                            detalle = re.match(r'^(?:RuntimeError|ValueError|FileNotFoundError): (.+)', linea)
                            if detalle:
                                trabajo['detalle'] = detalle[1]
                if proceso.wait() or trabajo.get('detalle') == ERROR_ESPACIO or not salida.is_file():
                    raise RuntimeError(trabajo.get('detalle') or 'No se pudo analizar el video. Revisá proceso.log.')
            captura = abrir_video(salida)
            try:
                if not captura.read()[0]:
                    raise RuntimeError('El video exportado quedó incompleto. Revisá proceso.log.')
            finally:
                captura.release()
            ffmpeg = shutil.which('ffmpeg')
            trabajo.update(progreso=96, mensaje='Preparando el video para el navegador…')
            if ffmpeg:
                preparar_visor(ffmpeg, salida, carpeta / 'visor.mp4')
                video_depuracion = ruta_resultado(carpeta, 'video_depuracion.mp4')
                if depurar and video_depuracion.is_file():
                    preparar_visor(ffmpeg, video_depuracion, ruta_resultado(carpeta, 'visor_depuracion.mp4'))
            artefactos = {}
            for nombre in sorted(RESULTADOS):
                archivo = ruta_resultado(carpeta, nombre)
                if archivo.is_file():
                    artefactos[nombre] = f'/resultado/{id_trabajo}/{nombre}'
            mensaje = 'Análisis listo'
            if modo_analisis == 'equipo':
                resumen = ruta_resultado(carpeta, 'resumen_tracking.json')
                if json.loads(resumen.read_text(encoding='utf-8'))['equipo_seleccionado'] is None:
                    mensaje = 'Análisis listo. Equipo sin confirmar.'
            trabajo.update(estado='listo', progreso=100, mensaje=mensaje, archivos=artefactos,
                           carpeta=str(carpeta))
        except (OSError, RuntimeError, ValueError, cv2.error) as error:
            mensaje = ERROR_ESPACIO if getattr(error, 'errno', None) == 28 else str(error)
            trabajo.update(estado='error', mensaje=mensaje)
        finally:
            trabajo.pop('previa', None)


def preparar_visor(ffmpeg, origen, destino):
    conversion = subprocess.run(
        [ffmpeg, '-nostdin', '-y', '-i', str(origen), '-c:v', 'libx264',
         '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', str(destino)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if conversion.returncode:
        destino.unlink(missing_ok=True)
