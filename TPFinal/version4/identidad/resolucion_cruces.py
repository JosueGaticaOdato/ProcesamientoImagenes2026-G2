"""Resuelve cruces ambiguos comparando caminos y evidencias entre anclas."""
from collections import defaultdict
from itertools import permutations

import numpy as np

from identidad.filas_pistas import coordenadas
from identidad.seguimiento_jugadores import SeguimientoJugadores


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
            colores = apariencia(partida + llegada, candidatos) if apariencia is not None and (rivales or largo) else None
            preferencia = np.zeros((len(partida), len(candidatos)), dtype=np.float32)
            identidad_visual = None
            if colores is not None:
                preferencia += .20 * (1 - np.maximum(colores[:len(partida)], colores[len(partida):]))
                identidad_visual = np.minimum(colores[0], colores[len(partida)])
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
            if raw_ancla >= 0 and raw_ancla == int(anclas[fin]['id_bytetrack']) != raw:
                continue
            if i in anclas:
                continue
            caja = coordenadas(fila)
            superpuestas = [f for f in por_frame[i] if f is not fila
                            and SeguimientoJugadores.iou(caja, coordenadas(f)) > .35]
            if superpuestas:
                continue
            recuperadas[i] = dict(fila, id=identidad['id'], equipo_bloqueado=equipo,
                                   origen='cruce_reconciliado', asignacion_conjunta=bool(rivales))
    return recuperadas
