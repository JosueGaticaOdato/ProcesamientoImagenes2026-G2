"""Sirve la interfaz local, las vistas previas y los archivos exportados."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from math import isfinite
import mimetypes
from pathlib import Path
import re
import shutil
from threading import Thread
from urllib.parse import parse_qs, urlsplit
from uuid import uuid4
import webbrowser

import cv2

from cancha.referencias import validar_referencias
from interfaz.archivos_web import ESTATICOS, RESULTADOS, VERSION, VIDEOS, ruta_resultado
from interfaz.trabajos_web import Aplicacion
from video.lectura import abrir_video, datos_video, posicionar, validar_inicio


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
                    posicionar(captura, inicio)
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
                  and re.fullmatch('[a-f0-9]{32}', partes[1]) and partes[2] in RESULTADOS):
                carpeta = self.app.carpeta / partes[1]
                nombre = partes[2]
                self.archivo(ruta_resultado(carpeta, nombre))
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
                if self.headers.get_content_type() != 'application/json' or not 0 < longitud <= 65536:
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
                usar_reid = datos.get('osnet', True)
                azul_blanco = datos.get('azul_blanco', False)
                camara_fija = datos.get('camara_fija', False)
                calibracion = datos.get('calibracion')
                depurar = datos.get('depurar_reaparicion', False)
                if (camara_fija or calibracion is not None) and modo_analisis != 'individual':
                    raise ValueError('La calibración requiere el modo individual.')
                if depurar and modo_analisis != 'individual':
                    raise ValueError('El diagnóstico visual requiere el modo individual.')
                if calibracion is not None:
                    validar_referencias(calibracion)
                if any(type(v) is not bool for v in (datos.get('ocr'), usar_reid, azul_blanco, camara_fija, depurar)):
                    raise ValueError('Opciones de análisis inválidas.')
                if not requiere_seleccion:
                    punto = None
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
                           punto, datos['ocr'], nombre, modo_analisis, usar_reid, azul_blanco,
                           calibracion, camara_fija, depurar), daemon=True).start()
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--puerto', type=int, default=8765)
    parser.add_argument('--sin-abrir', action='store_true', help='No abrir el navegador al iniciar')
    opciones = parser.parse_args()
    with ThreadingHTTPServer(('127.0.0.1', opciones.puerto), Peticion) as servidor:
        servidor.app = Aplicacion(VERSION / 'resultados_web')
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
