"""Reconstruye continuidad en pistas locales entre observaciones corroboradas."""
from collections import defaultdict

import numpy as np

from identidad.filas_pistas import coordenadas
from identidad.seguimiento_jugadores import SeguimientoJugadores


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
