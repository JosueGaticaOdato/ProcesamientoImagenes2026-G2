"""Selecciona un ID de version2 y exporta su recorrido en imagen o cancha."""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def argumentos():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, help='Ruta al video de entrada')
    parser.add_argument('--inicio', type=float, default=0, help='Segundo inicial')
    parser.add_argument('--segundos', type=float, default=0, help='Duración; 0 llega al final')
    parser.add_argument('--id', type=int, help='ID individual confirmado por version2')
    parser.add_argument('--margen', type=float, default=0.25,
                        help='Margen alrededor del jugador resaltado, fracción de alto de caja')
    parser.add_argument('--salida', default='tracking_individual.mp4')
    parser.add_argument('--calibracion', help='JSON con cuatro esquinas del piso')
    parser.add_argument('--ancho-cancha', type=float, default=28)
    parser.add_argument('--alto-cancha', type=float, default=15)
    parser.add_argument('--sin-reid', action='store_true')
    parser.add_argument('--verificar-dorsales', action='store_true')
    return parser.parse_args()


def cargar_calibracion(ruta, ancho, alto):
    if not ruta:
        return None
    datos = json.loads(Path(ruta).read_text(encoding='utf-8'))
    puntos = np.asarray(datos['puntos_imagen'], dtype=np.float32)
    if puntos.shape != (4, 2):
        raise ValueError('puntos_imagen debe contener cuatro pares [x, y] ordenados TL, TR, BR, BL')
    ancho = float(datos.get('ancho_m', ancho))
    alto = float(datos.get('alto_m', alto))
    destino = np.asarray([[0, 0], [ancho, 0], [ancho, alto], [0, alto]], dtype=np.float32)
    return cv2.getPerspectiveTransform(puntos, destino)


def ejecutar(args):
    raiz = Path(__file__).resolve().parents[1] / 'version2'
    if not raiz.is_dir():
        raise FileNotFoundError(f'No se encuentra la implementación base: {raiz}')
    sys.path.insert(0, str(raiz))
    import main as base

    video = Path(args.video).expanduser().resolve()
    if not video.is_file():
        raise FileNotFoundError(f'No existe el video: {video}')
    salida = Path(args.salida).expanduser().resolve()
    salida.parent.mkdir(parents=True, exist_ok=True)
    base.VIDEO = str(video)
    base.SEGUNDO_INICIO = args.inicio
    base.USAR_REID = base.USAR_REID and not args.sin_reid
    base.USAR_OCR_DORSALES = args.verificar_dorsales
    base.MOSTRAR_VISTA_PREVIA = False
    base.SALIDA = str(salida)
    base.ID_SEGUIMIENTO_INDIVIDUAL = args.id
    base.MARGEN_SEGUIMIENTO_INDIVIDUAL = max(0.0, args.margen)
    # El parser de version2 controla también duración y opciones heredadas.
    sys.argv = [str(raiz / 'main.py'), '--inicio', str(args.inicio),
                '--segundos', str(args.segundos), '--salida', str(salida)]
    if args.sin_reid:
        sys.argv.append('--sin-reid')
    if args.verificar_dorsales:
        sys.argv.append('--verificar-dorsales')
    base.procesar_video()

    carpeta_base = salida.with_suffix('')
    trayectorias = carpeta_base / 'trayectorias.csv'
    if not trayectorias.is_file():
        raise RuntimeError('version2 no generó trayectorias.csv; compruebe que el video produjo frames')
    with trayectorias.open(newline='', encoding='utf-8') as archivo:
        filas = list(csv.DictReader(archivo))
    ids = sorted({int(f['id']) for f in filas if f.get('id', '').strip()})
    print('IDs confirmados:', ', '.join(map(str, ids)) if ids else 'ninguno')
    if args.id is None:
        print('Vuelva a ejecutar con --id N para exportar y dibujar el recorrido individual.')
        return
    seleccion = [f for f in filas if f.get('id', '').strip() and int(f['id']) == args.id]
    if not seleccion:
        raise ValueError(f'El ID {args.id} no aparece en la trayectoria. IDs disponibles: {ids}')

    print(f'Video individual (jugador en color, resto en gris): {salida}')

    homografia = cargar_calibracion(args.calibracion, args.ancho_cancha, args.alto_cancha)
    ancho, alto = args.ancho_cancha, args.alto_cancha
    if args.calibracion:
        config = json.loads(Path(args.calibracion).read_text(encoding='utf-8'))
        ancho = float(config.get('ancho_m', ancho))
        alto = float(config.get('alto_m', alto))
    destino = salida.with_suffix('')
    destino.mkdir(parents=True, exist_ok=True)
    puntos = []
    salida_csv = destino / 'trayectoria.csv'
    campos = ['frame', 'segundo_video', 'id', 'equipo', 'dorsal', 'x_px', 'y_px',
              'x1_px', 'y1_px', 'x2_px', 'y2_px', 'x_m', 'y_m']
    with salida_csv.open('w', newline='', encoding='utf-8-sig') as archivo:
        writer = csv.DictWriter(archivo, fieldnames=campos)
        writer.writeheader()
        for fila in seleccion:
            x1, y1 = float(fila['x1']), float(fila['y1'])
            x2, y2 = float(fila['x2']), float(fila['y2'])
            x, y = (x1 + x2) / 2, y2
            xm = ym = ''
            if homografia is not None:
                coords = cv2.perspectiveTransform(np.asarray([[[x, y]]], np.float32), homografia)[0, 0]
                xm, ym = float(coords[0]), float(coords[1])
            writer.writerow({'frame': fila['frame'], 'segundo_video': fila['segundo_video'],
                             'id': args.id, 'equipo': fila.get('equipo_bloqueado', ''),
                             'dorsal': fila.get('dorsal_consenso', ''), 'x_px': x, 'y_px': y,
                             'x1_px': x1, 'y1_px': y1, 'x2_px': x2, 'y2_px': y2,
                             'x_m': xm, 'y_m': ym})
            puntos.append((xm, ym) if homografia is not None else (x, y))

    lienzo = np.full((720, 1280, 3), 245, dtype=np.uint8)
    if homografia is not None:
        cv2.rectangle(lienzo, (100, 70), (1180, 650), (80, 80, 80), 3)
        cv2.putText(lienzo, f'Cancha {ancho:g} x {alto:g} m', (100, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (30, 30, 30), 2)
        pixels = [(100 + int(np.clip(float(x) / ancho, 0, 1) * 1080),
                   70 + int(np.clip(float(y) / alto, 0, 1) * 580)) for x, y in puntos]
    else:
        cv2.putText(lienzo, 'Recorrido en pixeles de imagen', (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (30, 30, 30), 2)
        valores = np.asarray(puntos, dtype=float)
        xmin, ymin = valores.min(axis=0)
        xmax, ymax = valores.max(axis=0)
        escala = min(1100 / max(xmax - xmin, 1), 580 / max(ymax - ymin, 1))
        pixels = [(90 + int((x - xmin) * escala), 80 + int((y - ymin) * escala)) for x, y in puntos]
    for a, b in zip(pixels, pixels[1:]):
        cv2.line(lienzo, a, b, (210, 100, 20), 3, cv2.LINE_AA)
    if pixels:
        cv2.circle(lienzo, pixels[0], 8, (30, 180, 30), -1)
        cv2.circle(lienzo, pixels[-1], 8, (20, 20, 220), -1)
    grafico = destino / 'recorrido.png'
    cv2.imwrite(str(grafico), lienzo)
    print(f'Trayectoria CSV: {salida_csv}')
    print(f'Recorrido gráfico: {grafico}')


if __name__ == '__main__':
    ejecutar(argumentos())
