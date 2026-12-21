"""Implementa la aplicacion web local y coordina solicitudes de analisis. Usa el servidor HTTP estandar, JSON y archivos estaticos; inicia el procesamiento y sirve cuadros y resultados."""
import argparse
from contextlib import closing
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import webbrowser
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import torch


VERSION = Path(__file__).resolve().parents[1]
PROYECTO = VERSION.parent
ESTATICOS = VERSION / 'web'
VIDEOS = {'.mp4', '.mkv', '.mov', '.avi', '.webm', '.m4v', '.ts'}
RESULTADOS = {'video.mp4', 'visor.mp4', 'recorrido_individual.png', 'mapa_calor_individual.png',
              'estadisticas_individual.json', 'jugador_refinado.csv', 'trayectorias.csv', 'metricas.csv',
              'recortes_jugador.zip'}
ERROR_ESPACIO = 'No hay espacio suficiente en el disco para guardar el análisis.'


class Aplicacion:
    def __init__(self, carpeta):
        self.carpeta = carpeta
        self.carpeta.mkdir(parents=True, exist_ok=True)
        self.entradas = {}
        self.trabajos = {}
        self.bloqueo = Lock()
        self.gpu_disponible = torch.cuda.is_available()
        for video in sorted(PROYECTO.iterdir(), key=lambda p: (
                p.name != 'videorecortado2.mp4', p.name != 'un_minuto.mp4', p.name.casefold())):
            if video.is_file() and video.suffix.lower() in VIDEOS:
                self.entradas[uuid4().hex] = (video, video.name)

    def procesar(self, id_trabajo, ruta, inicio, duracion, punto, ocr, nombre='', modo_analisis='individual',
                 mostrar_caracteristicas=False, dispositivo='cpu', opciones=None):
        trabajo = self.trabajos[id_trabajo]
        carpeta = self.carpeta / id_trabajo
        salida = carpeta / 'video.mp4'
        try:
            if shutil.disk_usage(self.carpeta).free == 0:
                raise RuntimeError(ERROR_ESPACIO)
            carpeta.mkdir()
            opciones = opciones or {}
            orden = [sys.executable, '-u', str(VERSION / 'main.py'), '--video', str(ruta),
                     '--inicio', str(inicio), '--segundos', str(duracion), '--avance-web',
                     '--salida', str(salida), '--dispositivo', dispositivo,
                     '--verificar-dorsales' if ocr else '--sin-ocr']
            if modo_analisis == 'individual':
                orden.extend(['--individual', '--nombre-jugador', nombre])
                if mostrar_caracteristicas:
                    orden.append('--mostrar-caracteristicas')
            elif modo_analisis == 'equipo':
                orden.append('--equipo')
            if punto is not None:
                orden.extend(['--seleccion', *map(str, punto)])
            if modo_analisis == 'individual' and (VERSION / 'modelos/osnet_x025_msmt17.pth').is_file():
                orden.append('--cruces-largos')
            ambiente = dict(os.environ, PYTHONIOENCODING='utf-8', OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS', '3'))
            print(f"\\n[web:{id_trabajo}] Iniciando: {' '.join(orden)}", flush=True)
            with (carpeta / 'proceso.log').open('w', encoding='utf-8') as log, subprocess.Popen(
                orden, cwd=PROYECTO, env=ambiente, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding='utf-8', errors='replace',
            ) as proceso:
                log.write(json.dumps(dict(video=ruta.name, inicio=inicio, duracion=duracion,
                                          punto=punto, modo=modo_analisis, ocr=ocr),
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
                        print(f'[web:{id_trabajo}] {linea.rstrip()}', flush=True)
                        log.write(linea)
                        avance = re.search(r'Frames procesados: (\d+) / (\d+)', linea)
                        if avance and int(avance[2]):
                            trabajo['progreso'] = min(82, round(82 * int(avance[1]) / int(avance[2])))
                        if 'Revisando reapariciones' in linea:
                            trabajo.update(progreso=85, mensaje='Refinando el seguimiento…')
                        if '[Errno 28]' in linea or 'No space left on device' in linea:
                            trabajo['detalle'] = ERROR_ESPACIO
                        elif 'RuntimeError:' in linea and trabajo.get('detalle') != ERROR_ESPACIO:
                            trabajo['detalle'] = linea.split('RuntimeError:', 1)[1].strip()
                if proceso.wait() or trabajo.get('detalle') == ERROR_ESPACIO or not salida.is_file():
                    raise RuntimeError(trabajo.get('detalle') or 'No se pudo analizar el video. Revisá proceso.log.')
            captura = cv2.VideoCapture(str(salida))
            try:
                if not captura.read()[0]:
                    raise RuntimeError('El video exportado quedó incompleto. Revisá proceso.log.')
            finally:
                captura.release()
            ffmpeg = shutil.which('ffmpeg')
            visor = carpeta / 'visor.mp4'
            trabajo.update(progreso=96, mensaje='Preparando el video para el navegador…')
            if ffmpeg:
                conversion = subprocess.run(
                    [ffmpeg, '-nostdin', '-y', '-i', str(salida), '-c:v', 'libx264',
                     '-preset', 'veryfast', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', '-an', str(visor)],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
                if conversion.returncode:
                    visor.unlink(missing_ok=True)
            carpeta_recortes = salida.with_suffix('') / 'recortes_jugador'
            if carpeta_recortes.is_dir():
                archivo_recortes = salida.with_suffix('') / 'recortes_jugador.zip'
                with ZipFile(archivo_recortes, 'w', compression=ZIP_DEFLATED) as paquete:
                    for recorte in sorted(carpeta_recortes.glob('frame_*.jpg')):
                        paquete.write(recorte, arcname=recorte.name)
            artefactos = {}
            for nombre in sorted(RESULTADOS):
                archivo = carpeta / nombre if nombre in ('video.mp4', 'visor.mp4') else salida.with_suffix('') / nombre
                if archivo.is_file():
                    artefactos[nombre] = f'/resultado/{id_trabajo}/{nombre}'
            proceso_log = carpeta / 'proceso.log'
            if proceso_log.is_file():
                artefactos['proceso.log'] = f'/resultado/{id_trabajo}/proceso.log'
            trabajo.update(estado='listo', progreso=100, mensaje='Análisis listo', archivos=artefactos,
                           carpeta=str(carpeta))
            print(f'[web:{id_trabajo}] Análisis finalizado. Resultados: {carpeta}', flush=True)
        except (OSError, RuntimeError) as error:
            mensaje = ERROR_ESPACIO if getattr(error, 'errno', None) == 28 else str(error)
            trabajo.update(estado='error', mensaje=mensaje)
            print(f'[web:{id_trabajo}] ERROR: {mensaje}', flush=True)
        finally:
            trabajo.pop('previa', None)


class Peticion(BaseHTTPRequestHandler):
    server_version = 'BasketAnalisis'

    @property
    def app(self):
        return self.server.app

    def responder(self, datos, estado=200):
        self.enviar(json.dumps(datos, ensure_ascii=False).encode(), 'application/json; charset=utf-8', estado)

    def enviar(self, datos, tipo, estado=200):
        self.send_response(estado)
        self.send_header('Content-Type', tipo)
        self.send_header('Content-Length', str(len(datos)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(datos)

    def local(self):
        host = self.headers.get('Host', '')
        if host in (f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'):
            origen = self.headers.get('Origin')
            if not origen or origen == f'http://{host}':
                return True
        self.send_error(403)
        return False

    def archivo(self, ruta):
        if not ruta.is_file():
            self.send_error(404)
            return
        total = ruta.stat().st_size
        primero, ultimo = 0, total - 1
        rango = self.headers.get('Range')
        if rango:
            limites = re.fullmatch(r'bytes=(\d*)-(\d*)', rango)
            if limites and limites[1]:
                primero = int(limites[1])
                if limites[2]:
                    ultimo = min(ultimo, int(limites[2]))
            elif limites and limites[2]:
                primero = max(0, total - int(limites[2]))
            if not limites or not any(limites.groups()) or primero > ultimo:
                self.send_response(416)
                self.send_header('Content-Range', f'bytes */{total}')
                self.end_headers()
                return
        self.send_response(206 if rango else 200)
        self.send_header('Content-Type', mimetypes.guess_type(ruta)[0] or 'application/octet-stream')
        self.send_header('Accept-Ranges', 'bytes')
        if ruta.parent == ESTATICOS:
            self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(ultimo - primero + 1))
        if rango:
            self.send_header('Content-Range', f'bytes {primero}-{ultimo}/{total}')
        self.end_headers()
        with ruta.open('rb') as fuente:
            fuente.seek(primero)
            restante = ultimo - primero + 1
            while restante:
                datos = fuente.read(min(restante, 256 * 1024))
                if not datos:
                    break
                self.wfile.write(datos)
                restante -= len(datos)

    def do_GET(self):
        if not self.local():
            return
        url = urlsplit(self.path)
        partes = url.path.strip('/').split('/')
        try:
            if url.path in ('/', '/estilos.css', '/app.js'):
                self.archivo(ESTATICOS / (partes[0] or 'index.html'))
            elif url.path == '/api/videos':
                self.responder([{'id': clave, 'nombre': nombre}
                                for clave, (_, nombre) in list(self.app.entradas.items())])
            elif url.path == '/api/config':
                self.responder({'gpu_disponible': self.app.gpu_disponible})
            elif len(partes) == 2 and partes[0] == 'video':
                self.archivo(self.app.entradas[partes[1]][0])
            elif len(partes) == 3 and partes[:2] == ['api', 'trabajo']:
                trabajo = self.app.trabajos[partes[2]].copy()
                previa = trabajo.pop('previa', None)
                desde = int(parse_qs(url.query).get('desde', ['-1'])[0])
                if previa is not None and previa['frame'] > desde and trabajo['estado'] == 'procesando':
                    trabajo['previa'] = previa
                self.responder(trabajo)
            elif url.path == '/api/cuadro':
                parametros = parse_qs(url.query)
                video, _ = self.app.entradas[parametros['id'][0]]
                segundo = float(parametros.get('segundo', ['0'])[0])
                captura = abrir_video(video)
                try:
                    fps, total = datos_video(captura)
                    inicio = validar_inicio(segundo, fps, total)
                    captura.set(cv2.CAP_PROP_POS_FRAMES, inicio)
                    ok, frame = captura.read()
                    if not ok:
                        raise ValueError('No se pudo leer el cuadro en ese segundo.')
                    factor = min(1., 1280 / frame.shape[1])
                    frame = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
                    ok, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 88])
                    if not ok:
                        raise ValueError('No se pudo preparar la vista previa.')
                    self.send_response(200)
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(jpg)))
                    self.send_header('X-Duracion', str(total / fps if total else 0))
                    self.send_header('Cache-Control', 'no-store')
                    self.end_headers()
                    self.wfile.write(jpg.tobytes())
                finally:
                    captura.release()
            elif (len(partes) == 3 and partes[0] == 'resultado'
                  and re.fullmatch('[a-f0-9]{32}', partes[1])
                  and (partes[2] in RESULTADOS or partes[2] == 'proceso.log')):
                carpeta = self.app.carpeta / partes[1]
                nombre = partes[2]
                self.archivo((carpeta if nombre in ('video.mp4', 'visor.mp4') else carpeta / 'video') / nombre)
            else:
                self.send_error(404)
        except ConnectionError:
            return
        except KeyError:
            self.responder({'error': 'El video o la corrida no está disponible.'}, 404)
        except (OSError, ValueError) as error:
            self.responder({'error': str(error)}, 400)

    def do_POST(self):
        if not self.local():
            return
        try:
            if urlsplit(self.path).path == '/api/subir':
                self.subir()
            elif self.path == '/api/analizar':
                longitud = int(self.headers.get('Content-Length', '0'))
                if self.headers.get_content_type() != 'application/json' or not 0 < longitud <= 4096:
                    raise ValueError('Solicitud de análisis inválida.')
                datos = json.loads(self.rfile.read(longitud))
                video, _ = self.app.entradas[datos['id']]
                duracion = float(datos['duracion'])
                modo_analisis = datos.get('modo', 'individual')
                if modo_analisis not in ('individual', 'equipo', 'todos'):
                    raise ValueError('Elegí un modo de seguimiento válido.')
                valores_punto = datos.get('punto')
                punto = tuple(map(float, valores_punto)) if valores_punto is not None else None
                requiere_seleccion = modo_analisis in ('individual', 'equipo')
                if (not isfinite(duracion) or duracion < 0
                        or (requiere_seleccion and (punto is None or len(punto) != 2
                            or not all(isfinite(valor) and 0 <= valor < 1 for valor in punto)))):
                    raise ValueError('Revisá la duración y seleccioná un jugador para ese modo.')
                dispositivo = datos.get('dispositivo', 'cpu')
                if dispositivo not in ('cpu', 'cuda') or (dispositivo == 'cuda' and not self.app.gpu_disponible):
                    raise ValueError('La GPU no está disponible en este equipo.')
                if type(datos.get('ocr')) is not bool:
                    raise ValueError('Opciones de análisis inválidas.')
                opciones = {}
                mostrar_caracteristicas = datos.get('mostrar_caracteristicas', False)
                if type(mostrar_caracteristicas) is not bool or (mostrar_caracteristicas and modo_analisis != 'individual'):
                    raise ValueError('El panel de características solo está disponible para Un jugador.')
                nombre = datos.get('nombre', '')
                if not isinstance(nombre, str):
                    raise ValueError('Ingresá un nombre válido.')
                nombre = ' '.join(nombre.split())
                if len(nombre) > 40 or not all(c.isprintable() for c in nombre):
                    raise ValueError('El nombre puede tener hasta 40 caracteres visibles.')
                inicio = float(datos['inicio'])
                captura = abrir_video(video)
                try:
                    validar_inicio(inicio, *datos_video(captura))
                finally:
                    captura.release()
                with self.app.bloqueo:
                    if any(t['estado'] == 'procesando' for t in self.app.trabajos.values()):
                        self.responder({'error': 'Hay un análisis en curso. Esperá a que termine.'}, 409)
                        return
                    id_trabajo = uuid4().hex
                    self.app.trabajos[id_trabajo] = dict(estado='procesando', progreso=0,
                                                         mensaje='Analizando el video…', modo=modo_analisis)
                    Thread(target=self.app.procesar, args=(id_trabajo, video, inicio, duracion,
                           punto, datos['ocr'], nombre, modo_analisis, mostrar_caracteristicas,
                           dispositivo, opciones), daemon=True).start()
                self.responder({'id': id_trabajo}, 202)
            else:
                self.send_error(404)
        except ConnectionError:
            return
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.responder({'error': str(error) or 'Solicitud inválida.'}, 400)

    def subir(self):
        nombre = Path(parse_qs(urlsplit(self.path).query)['nombre'][0]).name
        sufijo = Path(nombre).suffix.lower()
        longitud = int(self.headers.get('Content-Length', '0'))
        if (sufijo not in VIDEOS or not 0 < longitud <= shutil.disk_usage(self.app.carpeta).free
                or self.headers.get_content_type() != 'application/octet-stream'):
            raise ValueError('Elegí un video compatible y verificá el espacio disponible.')
        clave = uuid4().hex
        ruta = self.app.carpeta / f'{clave}{sufijo}'
        try:
            with ruta.open('xb') as archivo:
                while longitud:
                    parte = self.rfile.read(min(longitud, 1024 * 1024))
                    if not parte:
                        raise ValueError('La carga del video se interrumpió.')
                    archivo.write(parte)
                    longitud -= len(parte)
            captura = abrir_video(ruta)
            captura.release()
        except (OSError, ValueError):
            ruta.unlink(missing_ok=True)
            raise
        self.app.entradas[clave] = (ruta, nombre)
        self.responder({'id': clave, 'nombre': nombre}, 201)


def abrir_video(ruta):
    captura = cv2.VideoCapture(str(ruta))
    if not captura.isOpened():
        captura.release()
        raise ValueError('No se pudo abrir el video.')
    return captura


def datos_video(captura):
    fps = captura.get(cv2.CAP_PROP_FPS)
    total = int(captura.get(cv2.CAP_PROP_FRAME_COUNT))
    if not isfinite(fps) or fps <= 0:
        raise ValueError('El archivo no tiene una frecuencia de cuadros válida.')
    return fps, total


def validar_inicio(segundo, fps, total):
    if not isfinite(segundo) or not 0 <= segundo < (total / fps if total > 0 else sys.maxsize / fps):
        raise ValueError('El segundo inicial está fuera del video.')
    return int(segundo * fps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--puerto', type=int, default=8765)
    parser.add_argument('--sin-abrir', action='store_true', help='No abrir el navegador al iniciar')
    opciones = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', opciones.puerto), Peticion) as servidor:
        servidor.app = Aplicacion(PROYECTO / 'resultados_web')
        url = f'http://127.0.0.1:{servidor.server_port}'
        print(f'Interfaz local: {url}', flush=True)
        if not opciones.sin_abrir:
            webbrowser.open(url)
        try:
            servidor.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    main()
