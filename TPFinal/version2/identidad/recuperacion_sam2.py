"""Propagación de máscara del jugador elegido en huecos del análisis guardado."""
from collections import deque
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from equipos.uniformes_partido import clasificar_uniforme_azul_blanco, uniforme_blanco_central
from deteccion.regiones_apariencia import (descriptor_rapido, detalles_inferiores, recortes_persona, similitud_inferior)
from video.movimiento_camara import MovimientoCamara, centro_predicho, trasladar_caja
from identidad.reidentificacion_osnet import Reidentificador


PESOS_SAM2 = Path(__file__).resolve().parents[1].joinpath('sam2.1_t.pt')
PESOS_YOLO = Path(__file__).resolve().parents[1].joinpath('yolo11s.pt')


def ventanas_sam2(observaciones, metricas, primero, total, fps):
    """Cada hueco parte de una observación limpia y se limita al mismo plano."""
    ancla = None
    meta = {int(f['frame']): f for f in metricas}
    inicio_hueco = None
    limite = max(1, round(4 * fps))
    for i in range(primero, total + 1):
        fila = observaciones.get(i)
        plano = meta.get(i, {})
        corte = any(plano.get(k) in (True, 'True') for k in ('cambio_de_plano', 'primer_plano'))
        if inicio_hueco is not None and (corte or fila is not None or i == total or i - ancla > limite):
            yield ancla, inicio_hueco, i
            inicio_hueco = None
        if corte or (ancla is not None and i - ancla > limite):
            ancla = None
        if i == total or corte:
            continue
        if fila is not None:
            if fila.get('solape_parcial') not in (True, 'True'):
                ancla = i
        elif ancla is not None and inicio_hueco is None:
            inicio_hueco = i


def ventanas_anteriores(observaciones, metricas, primero, anclas, fps):
    """Retroceder desde una reaparición confirmada hasta el hueco anterior."""
    meta = {int(f['frame']): f for f in metricas}
    for ancla in sorted(anclas):
        inicio = ancla
        for i in range(ancla - 1, max(primero - 1, ancla - round(2 * fps) - 1), -1):
            if (i in observaciones
                    or meta.get(i, {}).get('primer_plano') in (True, 'True')
                    or meta.get(i + 1, {}).get('cambio_de_plano') in (True, 'True')):
                break
            inicio = i
        if inicio < ancla:
            yield ancla, inicio, ancla + 1


def xyxy(fila):
    return np.array([float(fila[k]) for k in ('x1', 'y1', 'x2', 'y2')], dtype=np.float32)


def compatible(anterior, nueva, distancia=.46, centro_esperado=None, ancho_minimo=.45):
    alto = float(anterior[3] - anterior[1])
    alto_nuevo = float(nueva[3] - nueva[1])
    ancho = float(anterior[2] - anterior[0])
    ancho_nuevo = float(nueva[2] - nueva[0])
    if alto <= 0 or ancho <= 0:
        return False
    centro = (nueva[:2] + nueva[2:]) / 2
    salto = np.linalg.norm(centro - (anterior[:2] + anterior[2:]) / 2)
    if centro_esperado is not None:
        salto = min(salto, np.linalg.norm(centro - centro_esperado))
    return (.68 <= alto_nuevo / alto <= 1.48 and ancho_minimo <= ancho_nuevo / ancho <= 1.9
            and salto <= alto * distancia)


def recorte(imagen, box):
    alto, ancho = imagen.shape[:2]
    x1, y1, x2, y2 = np.rint(box).astype(int)
    return imagen[max(0, y1):min(alto, y2), max(0, x1):min(ancho, x2)]


def referencias_apariencia(cap, origen, observaciones, reid, tamano=None, partes=None, cabezas=None):
    limpias = [f for _, f in sorted(observaciones.items())
               if f.get('solape_parcial') not in (True, 'True')
               and not str(f.get('origen', '')).startswith(('sam2', 'redeteccion_apariencia'))]
    if not limpias:
        return np.empty((0, 512), dtype=np.float32)
    indices = np.linspace(0, len(limpias) - 1, min(8, len(limpias)), dtype=int)
    recortes = []
    for j in indices:
        fila = limpias[j]
        cap.set(cv2.CAP_PROP_POS_FRAMES, origen + int(fila['frame']))
        ok, frame = cap.read()
        if not ok:
            continue
        caja = xyxy(fila)
        if cabezas is not None:
            cabeza = recortes_persona(frame, caja).get('cabeza')
            if cabeza is not None:
                cabezas.append(descriptor_rapido(cabeza))
        if partes is not None:
            partes.append(detalles_inferiores(recorte(frame, caja), caja[3] < frame.shape[0] - 2))
        if tamano is not None:
            alto, ancho = frame.shape[:2]
            caja *= np.float32([tamano[0] / ancho, tamano[1] / alto] * 2)
            frame = cv2.resize(frame, tamano, interpolation=cv2.INTER_AREA)
        muestra = recorte(frame, caja)
        if min(muestra.shape[:2]) >= 12:
            recortes.append(muestra)
    return reid.extraer(recortes)


def apariencia_sam_compatible(local, global_, inferior=None, exigir_inferior=False):
    por_partes = inferior is not None and inferior >= .87 and local >= .66 and global_ >= .77
    return por_partes or (not exigir_inferior and (local >= .83 or (local >= .70 and global_ >= .87)))


def candidato_por_apariencia(candidatos, similitudes, ancla, distancia):
    """Exigir margen frente a los compañeros, incluso si solo uno queda cerca."""
    if not len(similitudes):
        return None
    orden = np.argsort(-similitudes)
    mejor = int(orden[0])
    if similitudes[mejor] < .86 or not compatible(ancla, candidatos[mejor][0], distancia):
        return None
    if len(orden) > 1 and similitudes[mejor] - similitudes[orden[1]] < .065:
        return None
    return candidatos[mejor][:2]


def candidato_apariencia_larga(candidatos, similitudes, inferiores, cabezas=None):
    """Sin posición reciente, exigir dos vistas y corroboración regional."""
    if similitudes.shape[1] < 2 or not len(candidatos):
        return None
    dos_vistas = np.sort(similitudes, axis=1)[:, -2:]
    cabeza_util = [False] * len(inferiores)
    regional = [.75 if valor is None else valor for valor in inferiores]
    if cabezas is not None:
        for j, cabeza in enumerate(cabezas):
            if inferiores[j] is None and cabeza is not None and cabeza >= .93:
                regional[j] = cabeza
                cabeza_util[j] = True
    costos = .70 * dos_vistas.mean(axis=1) + .30 * np.asarray(regional)
    orden = np.argsort(-costos)
    mejor = int(orden[0])
    minimo_vistas = .90 if cabeza_util[mejor] else .82
    if (not candidatos[mejor][3] or dos_vistas[mejor, 0] < minimo_vistas
            or regional[mejor] < .88 or costos[mejor] < .87):
        return None
    if len(orden) > 1 and costos[mejor] - costos[orden[1]] < .06:
        return None
    return candidatos[mejor][:2]


def caja_principal(mascara):
    cantidad, _, estadisticas, _ = cv2.connectedComponentsWithStats(
        np.asarray(mascara, dtype=np.uint8), connectivity=8)
    if cantidad <= 1:
        return None
    indice = 1 + int(np.argmax(estadisticas[1:, cv2.CC_STAT_AREA]))
    x, y, ancho, alto, area = estadisticas[indice]
    if area < 36:
        return None
    return np.float32([x, y, x + ancho, y + alto])


def huecos_largos(observaciones, metricas, primero, total, fps):
    planos = {int(f['frame']): f for f in metricas}
    inicio = None
    for i in range(primero, total + 1):
        plano = planos.get(i, {})
        cercano = plano.get('primer_plano') in (True, 'True')
        corte = plano.get('cambio_de_plano') in (True, 'True')
        if inicio is not None and (i == total or cercano or corte or i in observaciones):
            if i - inicio >= max(6, round(.5 * fps)):
                yield inicio, i
            inicio = None
        if i < total and not cercano and i not in observaciones and inicio is None:
            inicio = i


def recorte_separado(box, otros, region=(.25, .22, .75, .57)):
    """Comprobar si una región relativa de la caja queda libre."""
    ancho, alto = box[2:] - box[:2]
    x1, y1, x2, y2 = region
    inicio = box[:2] + [x1 * ancho, y1 * alto]
    fin = box[:2] + [x2 * ancho, y2 * alto]
    area = max(1., float(np.prod(fin - inicio)))
    inter = np.maximum(0., np.minimum(fin, otros[:, 2:]) - np.maximum(inicio, otros[:, :2]))
    return not np.any(np.prod(inter, axis=1) > .25 * area)


def reanclar_pista_por_indumentaria(cap, fps, origen, observaciones, metricas, primero, total,
                                    pistas_por_frame, device):
    """Recuperar pistas locales estables con medias y zapatillas despejadas."""
    huecos = list(huecos_largos(observaciones, metricas, primero, total, fps))
    if not huecos or not pistas_por_frame:
        return {}
    reid = Reidentificador(device)
    partes = []
    galeria = referencias_apariencia(cap, origen, observaciones, reid, partes=partes)
    if len(galeria) < 2:
        return {}
    regiones = {'medias': (0., .75, 1., .90), 'zapatillas': (0., .88, 1., 1.)}
    cortes = {int(m['frame']) for m in metricas if any(
        m.get(k) in (True, 'True') for k in ('cambio_de_plano', 'primer_plano'))}
    semillas = {}
    for inicio, fin in huecos:
        ancla = observaciones.get(inicio - 1)
        if ancla is None:
            continue
        limites = [i for i in cortes if i < inicio]
        desde = max(max(limites, default=primero), inicio - round(.5 * fps))
        limpias = [i for i in range(desde, inicio) if i in observaciones
                   and observaciones[i].get('solape_parcial') not in (True, 'True')]
        if not limpias:
            continue
        caja_previa = xyxy(observaciones[limpias[-1]])
        equipo = str(ancla.get('equipo_bloqueado'))
        serie = []
        cap.set(cv2.CAP_PROP_POS_FRAMES, origen + inicio)
        for i in range(inicio, min(fin, inicio + round(1.2 * fps))):
            if i in cortes:
                break
            ok, frame = cap.read()
            if not ok:
                break
            filas = pistas_por_frame.get(i, ())
            cajas = np.asarray([xyxy(f) for f in filas], dtype=np.float32).reshape(-1, 4)
            aptos = []
            for j, (fila, box) in enumerate(zip(filas, cajas)):
                if int(fila['id_bytetrack']) < 0 or fila.get('solape_parcial') in (True, 'True'):
                    continue
                if not compatible(caja_previa, box, min(3., .6 + .16 * (i - inicio)),
                                   ancho_minimo=.35):
                    continue
                otros = np.delete(cajas, j, axis=0)
                if not all(recorte_separado(box, otros, region) for region in regiones.values()):
                    continue
                muestra = recorte(frame, box)
                detalles = detalles_inferiores(muestra, box[3] < frame.shape[0] - 2)
                if not regiones.keys() <= detalles.keys():
                    continue
                similitudes = [
                    min(float(vista[k] @ detalles[k]) for k in regiones)
                    for vista in partes if regiones.keys() <= vista.keys()
                ]
                if similitudes:
                    aptos.append((fila, muestra, max(similitudes)))
            ganador = None
            if aptos:
                vectores = reid.extraer([muestra for _, muestra, _ in aptos])
                cuerpo = np.sort(vectores @ galeria.T, axis=1)[:, -2:].mean(axis=1)
                orden = sorted(range(len(aptos)), key=lambda j: .35 * cuerpo[j] + .65 * aptos[j][2],
                               reverse=True)
                j = orden[0]
                fila, _, inferior = aptos[j]
                margen = min((.35 * (cuerpo[j] - cuerpo[k]) + .65 * (inferior - aptos[k][2])
                              for k in orden[1:]), default=1.)
                observado = str(fila.get('equipo_observado'))
                if (cuerpo[j] >= .55 and inferior >= .74 and margen >= .08
                        and (equipo not in ('0', '1') or observado in (equipo, 'None', ''))):
                    ganador = fila
            if ganador is None:
                serie.clear()
                continue
            if serie and (ganador['id_bytetrack'] != serie[-1]['id_bytetrack']
                          or not compatible(xyxy(serie[-1]), xyxy(ganador))):
                serie.clear()
            serie.append(ganador)
            if len(serie) >= 4:
                semillas.update({int(f['frame']): dict(
                    f, id=ancla['id'], equipo_bloqueado=ancla.get('equipo_bloqueado'),
                    origen='redeteccion_apariencia_indumentaria', partes_inferiores=True,
                    dorsal_verificado=False, dorsal_consenso='') for f in serie})
                break
    return semillas


def buscar_reapariciones(cap, fps, origen, observaciones, metricas, primero, total,
                         lector, equipo, dorsal, elegido, device='cpu', uniformes=None,
                         apariencia_larga=False):
    huecos = list(huecos_largos(observaciones, metricas, primero, total, fps))
    if not huecos:
        return {}
    equipo_conocido = equipo in ('0', '1')
    equipo_bloqueado = int(equipo) if equipo_conocido else None
    from ultralytics import YOLO

    detector = YOLO(str(PESOS_YOLO))
    reid = Reidentificador(device)
    partes = []
    cabezas = []
    galeria = referencias_apariencia(cap, origen, observaciones, reid, partes=partes, cabezas=cabezas)
    buscar_numero = bool(equipo_conocido and dorsal and lector is not None
                         and getattr(lector, 'disponible', lector.reader is not None))
    cortes = sorted(int(f['frame']) for f in metricas
                    if f.get('cambio_de_plano') in (True, 'True'))
    paso = max(3, round(fps * .20))
    semillas = {}
    print(f'YOLO: buscando reapariciones por apariencia y dorsal en {len(huecos)} tramos.', flush=True)
    for inicio, fin in huecos:
        cap.set(cv2.CAP_PROP_POS_FRAMES, origen + inicio)
        lecturas = []
        recientes = []
        recientes_largas = []
        corte = max((i for i in cortes if i <= inicio), default=primero)
        anclas = [f for i, f in {**observaciones, **semillas}.items()
                  if corte <= i < inicio and f.get('solape_parcial') not in (True, 'True')
                  and not str(f.get('origen', '')).startswith('redeteccion_apariencia')]
        ancla = max(anclas, key=lambda f: int(f['frame']), default=None)
        for i in range(inicio, fin):
            if not cap.grab():
                break
            if i % paso:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            cercana = ancla is not None and i - int(ancla['frame']) <= round(fps * 1.1)
            resultados = detector.predict(frame, classes=[0], conf=.28, imgsz=640,
                                          device=device, verbose=False)[0]
            boxes = resultados.boxes.xyxy.cpu().numpy()
            confianzas = resultados.boxes.conf.cpu().numpy()
            candidatos = []
            for j in np.argsort(-confianzas):
                box = boxes[j]
                regiones = recortes_persona(frame, box)
                torso = regiones.get('dorsal')
                observado, fuerte = None, False
                if equipo_conocido and torso is not None:
                    rgb = cv2.cvtColor(torso, cv2.COLOR_BGR2RGB)
                    observado, fuerte = (clasificar_uniforme_azul_blanco(rgb, True, shorts=regiones.get('shorts'))
                                         if uniformes is None else uniformes.clasificar(rgb))
                lectura_cercana = (buscar_numero and lecturas
                                    and i - lecturas[-1][0] <= round(.50 * fps)
                                    and compatible(lecturas[-1][1], box, .85))
                if not fuerte or str(observado) == equipo or lectura_cercana:
                    separado = recorte_separado(box, np.delete(boxes, j, axis=0))
                    candidatos.append((box, float(confianzas[j]), torso, separado))
            numeros = {}
            if buscar_numero:
                # Revisar todo el equipo. La confianza de YOLO mide la caja,
                # y puede ser menor precisamente durante un giro u oclusión.
                leer_torso = getattr(lector, 'leer_busqueda', lector.leer)
                numeros = {id(b): leer_torso(t) for b, _, t, _ in candidatos if t is not None}
            coincidencias = ([(b, c, separado) for b, c, _, separado in candidatos
                              if numeros.get(id(b)) == dorsal] if buscar_numero else [])
            if len(coincidencias) != 1:
                if not coincidencias and len(galeria) and (cercana or apariencia_larga and (partes or cabezas)):
                    validos = [(b, c, recorte(frame, b), separado) for b, c, _, separado in candidatos]
                    validos = [v for v in validos if min(v[2].shape[:2]) >= 12]
                    if validos:
                        vectores = reid.extraer([v[2] for v in validos])
                        comparaciones = vectores @ galeria.T
                        inferiores = [similitud_inferior(partes, detalles_inferiores(
                            imagen, b[3] < frame.shape[0] - 2)) if separado and partes else None
                            for b, _, imagen, separado in validos]
                        similitudes_cabeza = []
                        for box, _, _, separado in validos:
                            cabeza = None
                            if cabezas and separado:
                                otros = boxes[np.any(boxes != box, axis=1)]
                                if recorte_separado(box, otros, (.12, 0, .88, .22)):
                                    cabeza = recortes_persona(frame, box).get('cabeza')
                            descriptor = descriptor_rapido(cabeza) if cabeza is not None else None
                            similitudes_cabeza.append(
                                max(float(vista @ descriptor) for vista in cabezas)
                                if descriptor is not None else None)
                        if cercana:
                            similitudes = comparaciones.max(axis=1)
                            for j, (inferior, cabeza) in enumerate(zip(inferiores, similitudes_cabeza)):
                                if cabeza is not None:
                                    similitudes[j] = .92 * similitudes[j] + .08 * cabeza
                                if inferior is not None:
                                    similitudes[j] = .82 * similitudes[j] + .18 * inferior
                            elegido_apariencia = candidato_por_apariencia(
                                validos, similitudes, xyxy(ancla), .95)
                        else:
                            elegido_apariencia = candidato_apariencia_larga(
                                validos, comparaciones, inferiores, similitudes_cabeza)
                        if (elegido_apariencia is not None
                                and any(b is elegido_apariencia[0] and separado
                                        for b, _, _, separado in validos)
                                and numeros.get(id(elegido_apariencia[0])) in (None, dorsal)):
                            box, confianza = elegido_apariencia
                            serie = recientes if cercana else recientes_largas
                            if serie and (i - serie[-1][0] > paso or not compatible(serie[-1][1], box, .65)):
                                serie.clear()
                            serie.append((i, box, confianza))
                            if len(serie) == (3 if cercana else 4):
                                for indice, caja, conf in serie:
                                    semillas[indice] = dict(
                                        frame=indice, id=elegido, id_bytetrack=-1,
                                        equipo_bloqueado=equipo_bloqueado, dorsal_consenso='',
                                        dorsal_lectura='', dorsal_verificado=False,
                                        confianza=conf, origen=('redeteccion_apariencia' if cercana
                                                              else 'redeteccion_apariencia_larga'),
                                        solape_parcial=False,
                                        **dict(zip(('x1', 'y1', 'x2', 'y2'), caja)))
                                serie.pop(0)
                continue
            box, confianza, separado = coincidencias[0]
            if lecturas:
                anterior, previa, _, _ = lecturas[-1]
                if i - anterior > round(1.25 * fps) or not compatible(
                    previa, box, min(1.8, .75 + .35 * (i - anterior) / paso)
                ):
                    lecturas.clear()
            lecturas.append((i, box, confianza, separado))
            if len(lecturas) < 3:
                continue
            for indice, caja, conf, limpio in lecturas[-3:]:
                # Un recorte superpuesto puede sumar evidencia, pero el
                # reinicio de la máscara necesita un cuadro limpio.
                if not limpio or indice in semillas:
                    continue
                print(f'Dorsal {dorsal} confirmado otra vez. Ancla limpia en el cuadro {indice}.', flush=True)
                semillas[indice] = dict(
                    frame=indice, id=elegido, id_bytetrack=-1, equipo_bloqueado=equipo_bloqueado,
                    dorsal_consenso=dorsal, dorsal_lectura=dorsal, dorsal_verificado=True,
                    confianza=conf, origen='redeteccion_dorsal', solape_parcial=False,
                    **dict(zip(('x1', 'y1', 'x2', 'y2'), caja)))
    return semillas


def escribir_clip(cap, destino, origen, inicio, fin, fps, tamano, reverso=False):
    cap.set(cv2.CAP_PROP_POS_FRAMES, origen + inicio)
    escritor = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*'mp4v'), fps, tamano)
    try:
        if not escritor.isOpened():
            raise RuntimeError('No se pudo preparar el tramo temporal para SAM2.')
        cuadros = []
        for _ in range(inicio, fin):
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError('El tramo temporal de SAM2 está incompleto.')
            reducido = cv2.resize(frame, tamano, interpolation=cv2.INTER_AREA)
            if reverso:
                cuadros.append(reducido)
            else:
                escritor.write(reducido)
        for cuadro in reversed(cuadros):
            escritor.write(cuadro)
    finally:
        escritor.release()


def apoyo_mascara_pistas(mascara, pistas, escala):
    """Fracción de la silueta dentro de cada caja observada."""
    total = cv2.countNonZero(mascara)
    if not total:
        return {}
    return {int(f['id_bytetrack']): cv2.countNonZero(recorte(mascara, xyxy(f) * escala)) / total
            for f in pistas}


def rellenar_sam2(cap, fps, origen, observaciones, metricas, primero, total, device='cpu',
                  anclas=None, reverso=False, pistas_por_frame=None, uniformes=None,
                  solo_huecos_cerrados=False):
    if reverso:
        ventanas = list(ventanas_anteriores(observaciones, metricas, primero, anclas or (), fps))
    else:
        ventanas = [v for v in ventanas_sam2(observaciones, metricas, primero, total, fps)
                    if anclas is None or v[0] in anclas]
        if solo_huecos_cerrados:
            ventanas = [v for v in ventanas if v[2] in observaciones
                        and not observaciones[v[2]].get('solape_parcial') in (True, 'True')
                        and int(observaciones[v[0]]['id_bytetrack']) >= 0
                        and str(observaciones[v[0]]['id_bytetrack']) == str(observaciones[v[2]]['id_bytetrack'])]
    if not ventanas:
        return {}
    from ultralytics.models.sam import SAM2VideoPredictor

    predictor = SAM2VideoPredictor(overrides={
        'model': str(PESOS_SAM2), 'task': 'segment', 'mode': 'predict',
        'imgsz': 512, 'device': device, 'conf': .25, 'verbose': False,
        'save': False, 'show': False,
    })
    reid = Reidentificador(device)
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    proporcion = min(1., 640 / max(ancho, alto))
    reducido = tuple(max(2, round(n * proporcion / 2) * 2) for n in (ancho, alto))
    escala = np.array([reducido[0] / ancho, reducido[1] / alto] * 2, dtype=np.float32)
    partes = []
    galeria = referencias_apariencia(cap, origen, observaciones, reid, reducido, partes)
    recuperadas = {}
    print(f'SAM2: revisando {len(ventanas)} huecos con una pista de referencia.', flush=True)
    with TemporaryDirectory() as carpeta:
        for n, (ancla, hueco, fin) in enumerate(ventanas):
            referencia = observaciones[ancla]
            clip = Path(carpeta) / f'tramo_{n}.mp4'
            escribir_clip(cap, clip, origen, hueco if reverso else ancla, fin, fps, reducido, reverso)
            base = xyxy(referencia) * escala
            historial = deque([(0, base)], maxlen=5)
            camara = MovimientoCamara()
            plantilla = None
            fallos = 0
            with closing(predictor(source=str(clip), bboxes=[base.tolist()], stream=True)) as resultados:
                indices = range(ancla, hueco - 1, -1) if reverso else range(ancla, fin)
                for orden, (i, resultado) in enumerate(zip(indices, resultados)):
                    imagen = resultado.orig_img
                    desplazamiento = camara.actualizar(imagen)
                    if i == ancla:
                        plantilla = reid.extraer([recorte(imagen, base)])[0]
                        continue
                    if desplazamiento is not None:
                        historial = deque(((j, trasladar_caja(c, desplazamiento)) for j, c in historial),
                                          maxlen=5)
                    anterior = historial[-1][1]
                    centro_esperado = centro_predicho(historial, orden)
                    cajas = resultado.boxes
                    valido = False
                    por_partes = False
                    if plantilla is not None and cajas is not None and len(cajas) == 1 and resultado.masks is not None:
                        mascara = resultado.masks.data[0].cpu().numpy().astype(np.uint8)
                        if mascara.shape != imagen.shape[:2]:
                            mascara = cv2.resize(mascara, imagen.shape[1::-1], interpolation=cv2.INTER_NEAREST)
                        actual = caja_principal(mascara)
                        distancia = min(.85, .46 + .12 * fallos)
                        geometria = actual is not None and compatible(anterior, actual, distancia, centro_esperado)
                        perfil = (actual is not None and partes and not geometria
                                  and compatible(anterior, actual, distancia, centro_esperado, ancho_minimo=.30))
                        fragmento = recorte(imagen, actual) if geometria or perfil else None
                        if fragmento is not None and min(fragmento.shape[:2]) >= 12:
                            dorsal = fragmento[round(.16 * len(fragmento)):round(.54 * len(fragmento))]
                            rgb = cv2.cvtColor(dorsal, cv2.COLOR_BGR2RGB)
                            equipo, fuerte = (clasificar_uniforme_azul_blanco(rgb, True)
                                              if uniformes is None else uniformes.clasificar(rgb))
                            equipo_base = str(referencia['equipo_bloqueado'])
                            opuesto = fuerte and equipo_base in ('0', '1') and str(equipo) != equipo_base
                            if not opuesto:
                                apariencia = reid.extraer([fragmento])[0]
                                local = float(plantilla @ apariencia)
                                global_ = float(np.max(galeria @ apariencia)) if len(galeria) else local
                                valido = geometria and apariencia_sam_compatible(local, global_)
                                if (not valido and partes and local >= .66 and global_ >= .77
                                        and actual[3] - actual[1] >= .80 * (anterior[3] - anterior[1])):
                                    cap.set(cv2.CAP_PROP_POS_FRAMES, origen + i)
                                    ok, original = cap.read()
                                    if ok:
                                        caja_original = actual / escala
                                        inferior = similitud_inferior(
                                            partes, detalles_inferiores(recorte(original, caja_original),
                                                                        caja_original[3] < alto - 2))
                                        valido = apariencia_sam_compatible(local, global_, inferior,
                                                                           exigir_inferior=not geometria)
                                        por_partes = valido
                    if valido:
                        apoyos = apoyo_mascara_pistas(mascara, (pistas_por_frame or {}).get(i, ()), escala)
                        if solo_huecos_cerrados:
                            raw_referencia = int(referencia['id_bytetrack'])
                            propio = apoyos.get(raw_referencia, 0.)
                            rival = max((s for raw, s in apoyos.items() if raw != raw_referencia), default=0.)
                            valido = propio >= .5 and propio - rival >= .15
                    if valido:
                        historial.append((orden, actual))
                        fallos = 0
                        if hueco <= i < fin:
                            # La máscara aporta un recuadro observado. El mapa
                            # conserva un hueco si no hubo un apoyo corroborado.
                            recuperadas[i] = dict(
                                referencia, frame=i, origen='sam2_retroceso' if reverso else 'sam2',
                                id_bytetrack=-1, solape_parcial=True, partes_inferiores=por_partes,
                                apoyo_mascara=apoyos,
                                **dict(zip(('x1', 'y1', 'x2', 'y2'), actual / escala)))
                    else:
                        fallos += 1
                        if fallos >= 5:
                            break
            dataset = getattr(predictor, 'dataset', None)
            captura = getattr(dataset, 'cap', None)
            if captura is not None:
                captura.release()
    return recuperadas
