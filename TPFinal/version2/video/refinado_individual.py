"""Segunda pasada de exportación con pistas corroboradas por equipo y dorsal."""
import argparse
import csv
import json
from collections import defaultdict
from bisect import bisect_left, bisect_right
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from deteccion.lector_dorsal import LectorDorsal
from deteccion.regiones_apariencia import recortes_persona
from equipos.uniformes_partido import uniforme_blanco_central
from interfaz.presentacion_individual import agregar_mapa, resaltar_jugador
from identidad.reconciliacion_pistas import (enlazar_pista_tras_cruce, reanudar_desde_dorsal,
                                 reanudar_pista_ocluida, resolver_cruces, resolver_tramos)
from identidad.recuperacion_dorsal import (
    caja, confirmar_dorsal_recuperado, completar_lecturas, observaciones_refinadas,
    recuperar_por_dorsal, tramos_por_pista, verdadero,
)
from cancha.referencias import cargar_referencias
from interfaz.vista_individual import VistaIndividual
from equipos.uniformes import UniformesVideo


def refinar_exportacion(video, salida, filas, metricas, elegido, inicio, primero, total,
                        lector=None, referencias=(), excluir_inferior=0., camara_fija=False,
                        omitir_sin_mejora=True, sam2_device=None, pistas_locales=(), uniformes=None,
                        reid_cruces=False, cruces_largos=False, nombre_jugador=None,
                        identidad_estricta=False):
    """Reexamina las observaciones guardadas y renderiza el resultado aceptado."""
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise RuntimeError('No se pudo abrir el original para refinar el video.')
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            fps = 30.
        ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        origen = int(inicio * fps)

        def leer(fila):
            cap.set(cv2.CAP_PROP_POS_FRAMES, origen + int(fila['frame']))
            ok, frame = cap.read()
            torso = recortes_persona(frame, caja(fila)).get('dorsal') if ok else None
            if torso is not None:
                return lector.leer_busqueda(torso)

        def corroborar_equipo(fila, equipo):
            if uniformes is None and equipo != '1' or uniformes is not None and uniformes.centros is None:
                return False
            cap.set(cv2.CAP_PROP_POS_FRAMES, origen + int(fila['frame']))
            ok, frame = cap.read()
            if not ok:
                return False
            if uniformes is None:
                return uniforme_blanco_central(frame, caja(fila))
            torso = recortes_persona(frame, caja(fila)).get('dorsal')
            if torso is None:
                return False
            observado, fuerte = uniformes.clasificar(cv2.cvtColor(torso, cv2.COLOR_BGR2RGB))
            return fuerte and str(observado) == equipo

        filas = [f for f in filas if primero <= int(f['frame']) < total]
        ya_visibles = len({int(f['frame']) for f in filas if int(f['id']) == elegido})
        lector_disponible = lector is not None and getattr(lector, 'disponible', lector.reader is not None)
        observaciones, dorsal = observaciones_refinadas(
            filas, metricas, elegido, fps, leer if lector_disponible else None)
        if not identidad_estricta:
            observaciones.update(reanudar_pista_ocluida(
                pistas_locales, observaciones, metricas, fps, dorsal, corroborar_equipo))
            enlace = enlazar_pista_tras_cruce(pistas_locales, observaciones, metricas, fps, dorsal)
            if enlace:
                observaciones.update(enlace)
                observaciones.update(reanudar_pista_ocluida(
                    pistas_locales, observaciones, metricas, fps, dorsal, corroborar_equipo))
            observaciones.update(resolver_tramos(pistas_locales, observaciones, metricas, fps, dorsal))
        if lector_disponible:
            if dorsal is None:
                dorsal = confirmar_dorsal_recuperado(observaciones, leer, fps)
            observaciones.update(recuperar_por_dorsal(pistas_locales, observaciones, metricas, fps, dorsal, leer))
        sin_ancla_dorsal = identidad_estricta and dorsal is None
        if sam2_device is not None:
            from identidad.recuperacion_sam2 import buscar_reapariciones, reanclar_pista_por_indumentaria, rellenar_sam2
            pistas_por_frame = defaultdict(list)
            for pista in pistas_locales:
                pistas_por_frame[int(pista['frame'])].append(pista)
            recuperadas = rellenar_sam2(cap, fps, origen, observaciones, metricas, primero, total,
                                         sam2_device, pistas_por_frame=pistas_por_frame, uniformes=uniformes,
                                         solo_huecos_cerrados=identidad_estricta)
            observaciones.update(recuperadas)
            equipo = next((str(f['equipo_bloqueado']) for f in observaciones.values()
                           if int(f['id']) == elegido and verdadero(f.get('dorsal_verificado'))
                           and f.get('dorsal_consenso') == dorsal), None)
            if equipo is None:
                equipo = next((str(f['equipo_bloqueado']) for f in observaciones.values()
                               if int(f['id']) == elegido and str(f['equipo_bloqueado']) in ('0', '1')), None)
            semillas = {} if sin_ancla_dorsal else buscar_reapariciones(
                cap, fps, origen, observaciones, metricas, primero, total,
                lector, equipo, dorsal, elegido, sam2_device, uniformes=uniformes,
                apariencia_larga=cruces_largos)
            if identidad_estricta:
                semillas = {i: f for i, f in semillas.items() if f['origen'] == 'redeteccion_dorsal'}
            if cruces_largos and not dorsal and not sin_ancla_dorsal:
                semillas.update(reanclar_pista_por_indumentaria(
                    cap, fps, origen, {**observaciones, **semillas}, metricas, primero, total,
                    pistas_por_frame, sam2_device))
            if semillas and identidad_estricta:
                observaciones.update(semillas)
                observaciones.update(reanudar_desde_dorsal(
                    pistas_locales, observaciones, metricas, fps, dorsal, corroborar_equipo))
            elif semillas:
                observaciones.update(semillas)
                continuidad = resolver_tramos(pistas_locales, observaciones, metricas, fps, dorsal)
                anclas_dorsal = {i for i, f in semillas.items() if f['origen'] == 'redeteccion_dorsal'}
                anteriores = rellenar_sam2(cap, fps, origen, observaciones, metricas, primero, total,
                                            sam2_device, anclas=anclas_dorsal, reverso=True,
                                            pistas_por_frame=pistas_por_frame, uniformes=uniformes)
                observaciones.update(anteriores)
                recuperadas.update(anteriores)
                anclas_sam2 = set(semillas)
                if any(f['origen'] == 'redeteccion_apariencia_indumentaria' for f in semillas.values()):
                    observaciones.update({i: f for i, f in continuidad.items() if i not in observaciones})
                    anclas_sam2.update(continuidad)
                nuevas = rellenar_sam2(cap, fps, origen, observaciones, metricas, primero, total,
                                        sam2_device, anclas=anclas_sam2, pistas_por_frame=pistas_por_frame,
                                        uniformes=uniformes)
                observaciones.update(nuevas)
                recuperadas.update(nuevas)
                observaciones.update({i: f for i, f in continuidad.items() if i not in observaciones})
                observaciones.update(reanudar_desde_dorsal(
                    pistas_locales, observaciones, metricas, fps, dorsal, corroborar_equipo))
            por_numero = sum(f['origen'] == 'redeteccion_dorsal' for f in semillas.values())
            print(f'SAM2: {len(recuperadas)} cuadros; '
                  f'redetecciones por dorsal: {por_numero}; por apariencia: {len(semillas) - por_numero}.',
                  flush=True)
        similitud_cruce = None
        if reid_cruces:
            from identidad.reidentificacion_osnet import RUTA_PESOS, Reidentificador
            if RUTA_PESOS.is_file():
                modelo_cruce = None
                vistas_por_pista = defaultdict(list)
                for fila in filas:
                    if not verdadero(fila.get('solape_parcial')):
                        vistas_por_pista[str(fila['id']), int(fila['id_bytetrack'])].append(fila)
                for vistas in vistas_por_pista.values():
                    vistas.sort(key=lambda f: int(f['frame']))
                alcance = max(1, round(.35 * fps))

                @lru_cache(maxsize=192)
                def vectores(frame_indice, cajas):
                    nonlocal modelo_cruce
                    cap.set(cv2.CAP_PROP_POS_FRAMES, origen + frame_indice)
                    ok, imagen = cap.read()
                    if not ok:
                        return None
                    recortes = [recortes_persona(imagen, b).get('cuerpo') for b in cajas]
                    if any(r is None for r in recortes):
                        return None
                    if modelo_cruce is None:
                        modelo_cruce = Reidentificador(sam2_device or 'cpu')
                    return modelo_cruce.extraer(recortes)

                @lru_cache(maxsize=192)
                def galeria_extremo(indice, inicial, identidad, raw, sentido):
                    pista = vistas_por_pista[identidad, raw]
                    desde = indice - alcance if sentido < 0 else indice + 1
                    hasta = indice - 1 if sentido < 0 else indice + alcance
                    por_frame = lambda f: int(f['frame'])
                    cercanas = pista[bisect_left(pista, desde, key=por_frame):
                                     bisect_right(pista, hasta, key=por_frame)]
                    if sentido < 0:
                        cercanas.reverse()
                    muestras = [(indice, inicial)]
                    for fila in cercanas:
                        i = int(fila['frame'])
                        if abs(i - muestras[-1][0]) >= max(2, round(.10 * fps)):
                            muestras.append((i, tuple(caja(fila))))
                        if len(muestras) == 3:
                            break
                    halladas = []
                    for i, box in muestras:
                        vector = vectores(i, (box,))
                        if vector is not None:
                            halladas.append(vector[0])
                    return np.asarray(halladas)

                def similitud_cruce(extremos, candidatos):
                    c = vectores(int(candidatos[0]['frame']), tuple(tuple(caja(f)) for f in candidatos))
                    if c is None:
                        return None
                    puntuaciones = []
                    for j, fila in enumerate(extremos):
                        galeria = galeria_extremo(int(fila['frame']), tuple(caja(fila)), str(fila['id']),
                                                  int(fila['id_bytetrack']), -1 if j < len(extremos) // 2 else 1)
                        if not len(galeria):
                            return None
                        similitudes = galeria @ c.T
                        puntuaciones.append(np.sort(similitudes, axis=0)[-2:].mean(axis=0))
                    return np.asarray(puntuaciones)

        observaciones.update(resolver_cruces(
            pistas_locales, observaciones, metricas, fps, dorsal, filas, similitud_cruce,
            cruces_largos=cruces_largos and not identidad_estricta, solo_misma_pista=identidad_estricta))
        extras = len(observaciones) - ya_visibles
        if omitir_sin_mejora and extras <= 0:
            return None
        print(f'Refinado del dorsal {dorsal or "-"}: {extras} observaciones nuevas. Exportando MP4...', flush=True)

        grupos = defaultdict(list)
        for f in filas:
            grupos[int(f['frame'])].append(caja(f))
        planos = {int(f['frame']): f for f in metricas}
        vista = VistaIndividual(fps, camara_fija=camara_fija, referencias=referencias,
                               inicio=inicio + primero / fps, excluir_inferior=excluir_inferior,
                               video=str(video), procesar_sin_vista=True)
        vista.id = vista.pista = elegido
        posiciones_cancha = {}
        salida = Path(salida)
        cap.set(cv2.CAP_PROP_POS_FRAMES, origen + primero)
        carpeta = salida.with_suffix('')
        carpeta.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=salida.parent) as temporario:
            temporal = Path(temporario) / 'refinado.mp4'
            writer = cv2.VideoWriter(str(temporal), cv2.VideoWriter_fourcc(*'mp4v'), fps, (ancho, alto))
            try:
                if not writer.isOpened():
                    raise RuntimeError('No se pudo crear el MP4 refinado.')
                for i in range(primero, total):
                    ok, frame = cap.read()
                    if not ok:
                        raise RuntimeError(f'No se pudo releer el cuadro {i}.')
                    fila = observaciones.get(i)
                    jugador = None if fila is None else {
                        'jugador_id': elegido, 'equipo': fila['equipo_bloqueado'],
                        'confianza': float(fila.get('confianza') or 1.),
                        'ocluido': verdadero(fila.get('solape_parcial')), 'box': caja(fila),
                    }
                    plano = planos.get(i, {})
                    corte = verdadero(plano.get('cambio_de_plano'))
                    if corte:
                        vista.proyeccion.invalidar()
                    vista.presentar(frame, grupos[i], [jugador] if jugador else [],
                                   verdadero(plano.get('primer_plano')))
                    vista.registrar(i - primero, cambio_de_plano=corte)
                    punto_registrado = vista.recorrido.anterior
                    if punto_registrado is not None and punto_registrado[0] == i - primero:
                        posiciones_cancha[i] = punto_registrado[1]
                    imagen = resaltar_jugador(frame, vista.jugador_para_video(), nombre_jugador)
                    agregar_mapa(imagen, vista.recorrido.lienzo)
                    writer.write(imagen)
                    if i % max(1, int(fps * 3)) == 0:
                        cv2.imwrite(str(Path(temporario) / f'frame_{i:06d}.jpg'), imagen)
                    if i == total - 1:
                        cv2.imwrite(str(Path(temporario) / 'ultimo_frame.jpg'), imagen)
                    if (i - primero + 1) % 900 == 0:
                        print(f'Refinado: {i - primero + 1}/{total - primero} cuadros exportados.', flush=True)
            finally:
                writer.release()
            temporal.replace(salida)
            for captura in Path(temporario).glob('*.jpg'):
                captura.replace(carpeta / captura.name)
        cv2.imwrite(str(carpeta / 'recorrido_individual.png'), vista.recorrido.lienzo)
        vista.recorrido.exportar(carpeta, total - primero)
        exportadas = 0
        with (carpeta / 'jugador_refinado.csv').open('w', newline='', encoding='utf-8') as archivo:
            registro = csv.DictWriter(archivo, fieldnames=['frame', 'segundo_video', 'id',
                                                          'id_bytetrack', 'id_fuente', 'dorsal', 'origen',
                                                          'partes_inferiores', 'x1', 'y1', 'x2', 'y2',
                                                          'cancha_x_m', 'cancha_y_m', 'asignacion_conjunta'])
            registro.writeheader()
            for i, fila in sorted(observaciones.items()):
                if primero <= i < total:
                    x_m, y_m = posiciones_cancha.get(i, ('', ''))
                    registro.writerow(dict(frame=i, segundo_video=inicio + i / fps, id=elegido,
                                            id_bytetrack=fila['id_bytetrack'], id_fuente=fila['id'],
                                            dorsal=dorsal or '', origen=fila.get('origen', 'deteccion'),
                                            partes_inferiores=fila.get('partes_inferiores', False),
                                            asignacion_conjunta=fila.get('asignacion_conjunta', False),
                                            cancha_x_m=x_m, cancha_y_m=y_m,
                                            **dict(zip(('x1', 'y1', 'x2', 'y2'), caja(fila)))))
                    exportadas += 1
        return exportadas, extras, dorsal
    finally:
        cap.release()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', required=True, type=Path)
    parser.add_argument('--trayectorias', required=True, type=Path)
    parser.add_argument('--id', required=True, type=int)
    parser.add_argument('--salida', required=True, type=Path)
    parser.add_argument('--sam2', action='store_true', help='Rellenar huecos con SAM 2.1 Tiny')
    parser.add_argument('--sin-ocr', action='store_true', help='Refinar sin leer dorsales')
    parser.add_argument('--cruces-largos', action='store_true', help='Probar recuperacion extendida con OSNet')
    args = parser.parse_args()
    if args.video.resolve() == args.salida.resolve():
        parser.error('Elegí una salida distinta del video original.')
    with args.trayectorias.open(newline='', encoding='utf-8') as archivo:
        filas = list(csv.DictReader(archivo))
    with args.trayectorias.with_name('metricas.csv').open(newline='', encoding='utf-8') as archivo:
        metricas = list(csv.DictReader(archivo))
    ruta_pistas = args.trayectorias.with_name('pistas_locales.csv')
    ruta_uniformes = ruta_pistas.with_name('uniformes.json')
    uniformes = UniformesVideo(json.loads(ruta_uniformes.read_text(encoding='utf-8'))) if ruta_uniformes.is_file() else None
    pistas = []
    if ruta_pistas.is_file():
        with ruta_pistas.open(newline='', encoding='utf-8') as archivo:
            pistas = list(csv.DictReader(archivo))
    propios = [int(f['frame']) for f in filas if int(f['id']) == args.id]
    if not propios or not metricas:
        parser.error('El CSV no contiene cuadros del ID indicado.')
    referencias = cargar_referencias(args.video)
    sam2_device = None
    if args.sam2:
        import torch
        sam2_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    resultado = refinar_exportacion(
        args.video, args.salida, filas, metricas, args.id, float(metricas[0]['segundo_video']),
        min(propios), int(metricas[-1]['frame']) + 1, lector=LectorDorsal(activo=not args.sin_ocr),
        referencias=referencias, excluir_inferior=.15 if referencias else 0.,
        omitir_sin_mejora=False, sam2_device=sam2_device, pistas_locales=pistas, uniformes=uniformes,
        reid_cruces=True, cruces_largos=args.cruces_largos)
    print('Cuadros con jugador, observaciones recuperadas y dorsal:', resultado)
