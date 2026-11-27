"""Asocia tramos con evidencia confirmada sin cambiar la identidad seleccionada."""
from collections import defaultdict
from itertools import permutations

import numpy as np

from identidad.seguimiento_jugadores import SeguimientoJugadores


def fila_pista(frame, box, raw, confianza, equipo=None, ocluido=False, lectura=None):
    return dict(frame=frame, id_bytetrack=raw, confianza=confianza,
                equipo_observado=equipo, solape_parcial=ocluido, dorsal_lectura=lectura,
                **dict(zip(('x1', 'y1', 'x2', 'y2'), map(float, box))))


def coordenadas(fila):
    return np.array([float(fila[k]) for k in ('x1', 'y1', 'x2', 'y2')])


def reanudar_pista_ocluida(pistas, anclas, metricas, fps, dorsal, corroborar_equipo=None,
                           tolerar_equipo_incierto=False):
    """Reanuda la misma pista local después de un solape, usando cajas observadas."""
    por_pista = defaultdict(dict)
    por_frame = defaultdict(list)
    for fila in pistas:
        i, raw = int(fila['frame']), int(fila['id_bytetrack'])
        por_frame[i].append(fila)
        if raw >= 0:
            por_pista[raw][i] = fila
    cortes = {int(f['frame']) for f in metricas if any(
        f.get(k) in (True, 'True') for k in ('cambio_de_plano', 'primer_plano'))}
    equipos = {str(a['equipo_bloqueado']) for a in anclas.values()
               if str(a['equipo_bloqueado']) in ('0', '1')}
    if len(equipos) != 1:
        return {}
    equipo = equipos.pop()
    propuestas = defaultdict(list)
    for raw, pista in por_pista.items():
        respaldos = [i for i, a in sorted(anclas.items()) if i in pista and int(a['id_bytetrack']) == raw
                     and a.get('solape_parcial') not in (True, 'True')
                     and SeguimientoJugadores.iou(coordenadas(a), coordenadas(pista[i])) >= .75]
        if len(respaldos) < 2 and not any(anclas[i].get('dorsal_verificado') in (True, 'True')
                                          for i in respaldos):
            continue
        i = respaldos[-1]
        anterior = coordenadas(pista[i])
        ultimo_limpio = i
        ultimo_equipo = i
        pendiente = []
        for siguiente in sorted(j for j in pista if j > i):
            salto = siguiente - i
            if salto > max(1, round(.14 * fps)) or any(
                    j in cortes for j in range(i + 1, siguiente + 1)):
                break
            if siguiente != i + 1:
                pendiente.clear()
            i = siguiente
            fila = pista[i]
            caja = coordenadas(fila)
            observado = str(fila.get('equipo_observado'))
            ocluido = fila.get('solape_parcial') in (True, 'True')
            iou = SeguimientoJugadores.iou(anterior, caja)
            cerca = np.linalg.norm(SeguimientoJugadores.centro(caja) - SeguimientoJugadores.centro(anterior))
            compatible = iou >= .40 or (salto > 1 and iou >= .20
                                        and cerca <= .30 * (anterior[3] - anterior[1]))
            if (compatible and not ocluido and observado != equipo and corroborar_equipo is not None
                    and corroborar_equipo(fila, equipo)):
                fila = dict(fila, equipo_observado=equipo)
                observado = equipo
            if (i in cortes or not ocluido and observado in ('0', '1') and observado != equipo
                    or not ocluido and dorsal and fila.get('dorsal_lectura') not in ('', None, dorsal)
                    or not compatible
                    or i in anclas and anclas[i].get('solape_parcial') not in (True, 'True')
                    and SeguimientoJugadores.iou(caja, coordenadas(anclas[i])) < .70):
                break
            anterior = caja
            if i - ultimo_limpio > round(.80 * fps):
                break
            if (ocluido
                    or any(int(f['id_bytetrack']) != raw and SeguimientoJugadores.iou(caja, coordenadas(f)) > .35
                           for f in por_frame[i])):
                pendiente.clear()
                continue
            pendiente.append((i, fila))
            if len(pendiente) < 3:
                continue
            votos = sum(str(f.get('equipo_observado')) == equipo for _, f in pendiente[-3:])
            if votos:
                ultimo_equipo = i
            if votos < 2 and (not tolerar_equipo_incierto or i - ultimo_equipo > round(.40 * fps)):
                pendiente = pendiente[-2:]
                continue
            for j, candidata in pendiente:
                if j not in anclas:
                    propuestas[j].append(dict(candidata, id=anclas[respaldos[-1]]['id'],
                                              equipo_bloqueado=equipo, origen='reanudacion_pista'))
            ultimo_limpio = i
            pendiente.clear()
    return {i: fs[0] for i, fs in propuestas.items() if len(fs) == 1}


def reanudar_desde_dorsal(pistas, anclas, metricas, fps, dorsal, corroborar_equipo=None):
    """Vincula el OCR a una caja local inequívoca y sigue su pista en ambos sentidos."""
    por_frame = defaultdict(list)
    for fila in pistas:
        por_frame[int(fila['frame'])].append(fila)
    vinculadas = {}
    for i, ancla in anclas.items():
        if (ancla.get('origen') != 'redeteccion_dorsal'
                or ancla.get('dorsal_consenso') != dorsal):
            continue
        caja = coordenadas(ancla)
        orden = sorted(((SeguimientoJugadores.iou(caja, coordenadas(f)), k, f)
                        for k, f in enumerate(por_frame[i])), key=lambda item: item[0], reverse=True)
        if not orden:
            continue
        iou, _, fila = orden[0]
        if (iou < .68 or len(orden) > 1 and iou - orden[1][0] < .20
                or int(fila['id_bytetrack']) < 0
                or fila.get('solape_parcial') in (True, 'True') and iou < .85
                or str(fila.get('equipo_observado')) not in (str(ancla['equipo_bloqueado']), '', 'None')):
            continue
        vinculadas[i] = dict(ancla, id_bytetrack=fila['id_bytetrack'])
    if not vinculadas:
        return {}
    asociadas = dict(anclas)
    asociadas.update(vinculadas)
    propios = {int(f['id_bytetrack']) for f in vinculadas.values()}
    extendidas = reanudar_pista_ocluida(
        pistas, asociadas, metricas, fps, dorsal, corroborar_equipo, tolerar_equipo_incierto=True)
    invertir = lambda f: dict(f, frame=-int(f['frame']))
    anteriores = reanudar_pista_ocluida(
        [invertir(f) for f in pistas], {-i: invertir(f) for i, f in asociadas.items()},
        [dict(f, frame=-int(f['frame']) + 1) for f in metricas], fps, dorsal,
        (lambda f, e: corroborar_equipo(invertir(f), e)) if corroborar_equipo else None,
        tolerar_equipo_incierto=True)
    recuperadas = {i: f for i, f in extendidas.items() if int(f['id_bytetrack']) in propios}
    for i, f in anteriores.items():
        if int(f['id_bytetrack']) in propios:
            recuperadas.setdefault(-i, invertir(f))
    return {i: dict(f, origen='continuidad_dorsal') for i, f in recuperadas.items()}


def enlazar_pista_tras_cruce(pistas, anclas, metricas, fps, dorsal):
    """Identifica una pista nueva cuando la del compañero sigue ocupada."""
    limpias = [(i, f) for i, f in sorted(anclas.items()) if f.get('solape_parcial') not in (True, 'True')]
    if not limpias:
        return {}
    i, ultima = limpias[-1]
    raw = int(ultima['id_bytetrack'])
    equipo = str(ultima['equipo_bloqueado'])
    if raw < 0 or equipo not in ('0', '1'):
        return {}
    por_pista = defaultdict(dict)
    limite = max(4, round(.45 * fps))
    for f in pistas:
        j = int(f['frame'])
        if i - 3 <= j <= i + limite + 3:
            por_pista[int(f['id_bytetrack'])][j] = f
    propia = por_pista[raw]
    if not propia:
        return {}
    fin = max(propia)
    cierre = propia[fin]
    if fin <= i or cierre.get('solape_parcial') not in (True, 'True'):
        return {}
    caja = coordenadas(cierre)
    alto = max(1., caja[3] - caja[1])
    centro = SeguimientoJugadores.centro(caja)
    rivales = [p for k, p in por_pista.items() if k != raw and fin in p
               and min(p) <= i and max(p) >= fin + 3
               and str(p[fin].get('equipo_observado')) == equipo
               and SeguimientoJugadores.iou(coordenadas(p[fin]), caja) > .10]
    if not rivales:
        return {}
    candidatos = []
    for k, pista in por_pista.items():
        if k < 0 or not fin < min(pista) <= i + limite:
            continue
        inicio = min(pista)
        for j in range(inicio, min(inicio + 4, i + limite + 1)):
            trio = [pista.get(f) for f in range(j, j + 3)]
            if any(f is None or str(f.get('equipo_observado')) != equipo
                   or f.get('solape_parcial') in (True, 'True')
                   or dorsal and f.get('dorsal_lectura') not in ('', None, dorsal) for f in trio):
                continue
            cajas = [coordenadas(f) for f in trio]
            if (np.linalg.norm(SeguimientoJugadores.centro(cajas[0]) - centro) > .65 * alto
                    or not .72 <= (cajas[0][3] - cajas[0][1]) / alto <= 1.38
                    or any(SeguimientoJugadores.iou(a, b) < .50 for a, b in zip(cajas, cajas[1:]))):
                continue
            if any(i < int(f['frame']) <= j + 2 and any(f.get(k) in (True, 'True')
                   for k in ('cambio_de_plano', 'primer_plano')) for f in metricas):
                break
            candidatos.append(trio)
            break
    if len(candidatos) != 1:
        return {}
    return {int(f['frame']): dict(f, id=ultima['id'], equipo_bloqueado=equipo, origen='pista_tras_cruce')
            for f in candidatos[0]}


def puntuar_camino(transiciones):
    ida = [np.zeros(1)]
    for costo in transiciones:
        ida.append(np.min(ida[-1][:, None] + costo, axis=0))
    vuelta = np.zeros(1)
    for j in range(len(ida) - 2, 0, -1):
        vuelta = np.min(transiciones[j] + vuelta[None, :], axis=1)
        yield j, ida[j] + vuelta


def resolver_cruces(pistas, anclas, metricas, fps, dorsal, otras_identidades=(), apariencia=None,
                    cruces_largos=False, solo_misma_pista=False):
    """Puntúa cada candidato desde las dos cajas confirmadas que rodean el hueco."""
    por_frame = defaultdict(list)
    for fila in pistas:
        por_frame[int(fila['frame'])].append(fila)
    companeros = defaultdict(dict)
    for fila in otras_identidades:
        if fila.get('solape_parcial') not in (True, 'True'):
            companeros[int(fila['frame'])][str(fila['id'])] = fila
    cortes = {int(f['frame']) for f in metricas if any(
        f.get(k) in (True, 'True') for k in ('cambio_de_plano', 'primer_plano'))}
    limpias = sorted(i for i, f in anclas.items() if f.get('solape_parcial') not in (True, 'True'))
    recuperadas = {}
    for inicio, fin in zip(limpias, limpias[1:]):
        largo = fin - inicio > round(1.5 * fps)
        if (not 1 < fin - inicio <= round(3 * fps) or largo and (not cruces_largos or apariencia is None)
                or any(i in cortes for i in range(inicio, fin + 1))):
            continue
        identidad = anclas[inicio]
        if solo_misma_pista and (int(identidad['id_bytetrack']) < 0
                or int(identidad['id_bytetrack']) != int(anclas[fin]['id_bytetrack'])):
            continue
        equipo = str(identidad['equipo_bloqueado'])
        izquierda, derecha = companeros[inicio], companeros[fin]
        rivales = [k for k in izquierda.keys() & derecha.keys() if k != str(identidad['id'])
                   and all(str(grupo[k]['equipo_bloqueado']) == equipo for grupo in (izquierda, derecha))
                   and all(np.linalg.norm(coordenadas(grupo[k])[:2] - coordenadas(ancla)[:2])
                           <= 1.5 * (float(ancla['y2']) - float(ancla['y1']))
                           for grupo, ancla in ((izquierda, identidad), (derecha, anclas[fin])))]
        rivales.sort(key=lambda k: (np.linalg.norm(coordenadas(izquierda[k])[:2] - coordenadas(identidad)[:2]), k))
        rivales = rivales[:3]
        partida = [identidad, *(izquierda[k] for k in rivales)]
        llegada = [anclas[fin], *(derecha[k] for k in rivales)]
        camino = [partida]
        cuadros = [inicio]
        for i in range(inicio + 1, fin):
            candidatos = [f for f in por_frame[i] if str(f.get('equipo_observado')) in (equipo, 'None', '')
                          and (rivales or not dorsal or f.get('dorsal_lectura') in (None, '', dorsal))]
            if (rivales or largo) and len(candidatos) > 6:
                t = (i - inicio) / (fin - inicio)
                centros = [SeguimientoJugadores.centro(coordenadas(a) * (1 - t) + coordenadas(b) * t)
                           for a, b in zip(partida, llegada)]
                candidatos.sort(key=lambda f: min(np.linalg.norm(
                    SeguimientoJugadores.centro(coordenadas(f)) - c) for c in centros))
                candidatos = candidatos[:6]
            if candidatos:
                camino.append(candidatos)
                cuadros.append(i)
        camino.append(llegada)
        cuadros.append(fin)
        saltos = [b - a for a, b in zip(cuadros, cuadros[1:])]
        if len(camino) < 3 or max(saltos) > (max(2, round(.13 * fps)) if largo else 1):
            continue
        preferencias = []
        respaldos = []
        for j, candidatos in enumerate(camino[1:-1], 1):
            mascara = anclas.get(cuadros[j], {})
            apoyos = mascara.get('apoyo_mascara', {})
            colores = apariencia(partida + llegada, candidatos) if apariencia is not None and (rivales or largo) else None
            preferencia = np.zeros((len(partida), len(candidatos)), dtype=np.float32)
            identidad_visual = None
            if colores is not None:
                preferencia += .20 * (1 - np.maximum(colores[:len(partida)], colores[len(partida):]))
                identidad_visual = np.minimum(colores[0], colores[len(partida)])
            if apoyos:
                preferencia[0] += [.12 * (1 - apoyos.get(int(f['id_bytetrack']), 0.)) for f in candidatos]
            preferencias.append(preferencia)
            respaldos.append(identidad_visual)
        transiciones = []
        for anterior, actual, salto in zip(camino, camino[1:], saltos):
            izquierda = np.stack([coordenadas(f) for f in anterior])
            derecha = np.stack([coordenadas(f) for f in actual])
            ca = (izquierda[:, :2] + izquierda[:, 2:]) / 2
            cb = (derecha[:, :2] + derecha[:, 2:]) / 2
            alto = np.maximum(1, izquierda[:, 3] - izquierda[:, 1])
            distancia = np.linalg.norm(ca[:, None] - cb[None, :], axis=2) / alto[:, None]
            escala = (derecha[:, 3] - derecha[:, 1])[None, :] / alto[:, None]
            transiciones.append(np.where((distancia <= min(.65, .35 * salto)) & (escala >= .72) & (escala <= 1.38),
                                         distancia + .3 * np.abs(1 - escala), np.inf))
        for j in range(1, len(camino) - 1):
            mascara = anclas.get(cuadros[j], {})
            if str(mascara.get('origen', '')).startswith('sam2') and not rivales:
                caja_mascara = coordenadas(mascara)
                for k, fila in enumerate(camino[j]):
                    apoyo = mascara.get('apoyo_mascara', {}).get(int(fila['id_bytetrack']))
                    if apoyo is None:
                        apoyo = SeguimientoJugadores.iou(coordenadas(fila), caja_mascara)
                    transiciones[j - 1][:, k] += .08 * (1 - apoyo)
        estados = None
        if rivales:
            cantidad = len(partida)
            extremos = np.arange(cantidad)[None, :]
            estados = [extremos]
            for candidatos in camino[1:-1]:
                opciones = [p for p in permutations(range(len(candidatos)), cantidad)
                            if not dorsal or candidatos[p[0]].get('dorsal_lectura') in ('', None, dorsal)]
                estados.append(np.asarray(opciones, dtype=int).reshape(-1, cantidad))
            estados.append(extremos)
            if any(not len(estado) for estado in estados):
                continue
            transiciones = [sum(costo[a[:, k, None], b[None, :, k]].astype(np.float32) for k in range(cantidad))
                             for a, b, costo in zip(estados, estados[1:], transiciones)]
            for j, opciones in enumerate(estados[1:-1], 1):
                transiciones[j - 1] += preferencias[j - 1][np.arange(cantidad), opciones].sum(axis=1)
        elif largo:
            for j, preferencia in enumerate(preferencias):
                transiciones[j] += preferencia[0]
        for j, costos in puntuar_camino(transiciones):
            if estados is not None:
                mejores = np.full(len(camino[j]), np.inf)
                np.minimum.at(mejores, estados[j][:, 0], costos)
                costos = mejores
            orden = np.argsort(costos)
            elegido = orden[0]
            if not np.isfinite(costos[elegido]):
                continue
            if len(orden) > 1 and costos[orden[1]] - costos[elegido] < .12:
                continue
            if largo:
                visual = respaldos[j - 1]
                if visual is None or visual[elegido] < .82 or any(
                        visual[k] > visual[elegido] - .06 for k in range(len(visual)) if k != elegido):
                    continue
            i = cuadros[j]
            fila = camino[j][elegido]
            raw = int(fila['id_bytetrack'])
            raw_ancla = int(identidad['id_bytetrack'])
            if solo_misma_pista and raw != raw_ancla:
                continue
            if (raw_ancla >= 0 and raw_ancla == int(anclas[fin]['id_bytetrack']) != raw
                    and anclas.get(i, {}).get('apoyo_mascara', {}).get(raw, 0.) < .85):
                continue
            if i in anclas and not str(anclas[i].get('origen', '')).startswith('sam2'):
                continue
            caja = coordenadas(fila)
            superpuestas = [f for f in por_frame[i] if f is not fila
                            and SeguimientoJugadores.iou(caja, coordenadas(f)) > .35]
            if superpuestas:
                apoyos = anclas.get(i, {}).get('apoyo_mascara', {})
                apoyo = apoyos.get(int(fila['id_bytetrack']), 0.)
                if apoyo < .70 or any(apoyo - apoyos.get(int(f['id_bytetrack']), 1.) < .25
                                      for f in superpuestas):
                    continue
                fila = dict(fila, solape_parcial=True)
            recuperadas[i] = dict(fila, id=identidad['id'], equipo_bloqueado=equipo,
                                   origen='cruce_bidireccional', asignacion_conjunta=bool(rivales))
    return recuperadas


def resolver_tramos(pistas, anclas, metricas, fps, dorsal):
    """Extiende anclas por cajas observadas del mismo tramo local."""
    def caja(fila):
        return np.array([float(fila[k]) for k in ('x1', 'y1', 'x2', 'y2')])

    def activa(valor):
        return valor in (True, 'True')

    cortes = {int(f['frame']) for f in metricas if activa(f.get('cambio_de_plano'))
              or activa(f.get('primer_plano'))}
    por_frame = defaultdict(list)
    for pista in pistas:
        if int(pista['id_bytetrack']) >= 0:
            por_frame[int(pista['frame'])].append(pista)
    tramos = []
    activos = {}
    for i, filas in sorted(por_frame.items()):
        for fila in filas:
            raw = int(fila['id_bytetrack'])
            anterior = activos.get(raw)
            box = caja(fila)
            if activa(fila.get('solape_parcial')) or i in cortes:
                activos.pop(raw, None)
                continue
            if anterior is not None:
                j, previa, tramo = anterior
                if i - j != 1 or SeguimientoJugadores.iou(previa, box) < .30:
                    anterior = None
            if anterior is None:
                tramo = []
                tramos.append(tramo)
            tramo.append((i, fila, box))
            activos[raw] = i, box, tramo
    propuestas = defaultdict(list)
    for tramo in tramos:
        respaldos = []
        for i, fila, box in tramo:
            ancla = anclas.get(i)
            if ancla is None or activa(ancla.get('solape_parcial')):
                continue
            iou = SeguimientoJugadores.iou(box, caja(ancla))
            if iou < .60:
                continue
            if any(o is not fila and SeguimientoJugadores.iou(caja(o), caja(ancla)) > iou - .15
                   for o in por_frame[i]):
                continue
            respaldos.append((i, ancla))
        if len(respaldos) < 2 and not any(activa(a.get('dorsal_verificado')) for _, a in respaldos):
            continue
        equipo = str(respaldos[0][1]['equipo_bloqueado'])
        color_opuesto = [i for i, f, _ in tramo if equipo in ('0', '1')
                         and str(f.get('equipo_observado')) in ('0', '1')
                         and str(f['equipo_observado']) != equipo]
        dorsal_opuesto = [i for i, f, _ in tramo
                          if dorsal and f.get('dorsal_lectura') not in (dorsal, None, '')]
        anclas_indumentaria = all(a.get('origen') == 'redeteccion_apariencia_indumentaria'
                                 for _, a in respaldos)
        if anclas_indumentaria and color_opuesto and color_opuesto[0] > respaldos[-1][0]:
            # La pista ya es continua y sin solapes. Una lectura breve de
            # color puede recuperarse al girar el jugador.
            votos_finales = [i for i, f, _ in tramo if i > color_opuesto[-1]
                             and str(f.get('equipo_observado')) == equipo]
            if any(c == a + 2 and b == a + 1 and c - color_opuesto[0] <= round(.5 * fps)
                   for a, b, c in zip(votos_finales, votos_finales[1:], votos_finales[2:])):
                color_opuesto = []
        incompatibles = color_opuesto + dorsal_opuesto
        if incompatibles:
            primero, ultimo = respaldos[0][0], respaldos[-1][0]
            if not anclas_indumentaria or any(primero <= i <= ultimo for i in incompatibles):
                continue
            anterior = max((i for i in incompatibles if i < primero), default=-1)
            posterior = min((i for i in incompatibles if i > ultimo), default=tramo[-1][0] + 1)
            tramo = [(i, f, box) for i, f, box in tramo if anterior < i < posterior]
        for i, fila, box in tramo:
            if i in anclas or min(abs(i - j) for j, _ in respaldos) > round(fps * 1.5):
                continue
            if any(o is not fila and SeguimientoJugadores.iou(caja(o), box) > .35
                   for o in por_frame[i]):
                continue
            propuestas[i].append(dict(fila, id=respaldos[0][1]['id'], equipo_bloqueado=equipo,
                                       origen='continuidad_pista'))
    return {i: fs[0] for i, fs in propuestas.items() if len(fs) == 1}
