"""Recupera observaciones mediante dorsales corroborados en archivos de pistas y trayectorias. Usa CSV y estructuras estandar de Python, con NumPy para comparar cajas."""
from collections import defaultdict

import numpy as np


def verdadero(valor):
    return valor is True or valor == 'True'


def caja(fila):
    return np.array([float(fila[k]) for k in ('x1', 'y1', 'x2', 'y2')])


def tramos_por_pista(filas, cortes, fps, continuidad_estricta=False, incluir_solapes=False):
    pistas = defaultdict(list)
    plano = 0
    for fila in sorted(filas, key=lambda f: int(f['frame'])):
        frame = int(fila['frame'])
        while plano < len(cortes) and cortes[plano] <= frame:
            plano += 1
        raw = int(fila['id_bytetrack'])
        if raw >= 0 and (incluir_solapes or not verdadero(fila.get('solape_parcial'))):
            pistas[(plano, raw)].append(fila)
    for pista in pistas.values():
        tramo = []
        anterior = None
        for fila in pista:
            actual = caja(fila)
            if tramo:
                gap = int(fila['frame']) - int(tramo[-1]['frame'])
                alto = max(1., anterior[3] - anterior[1])
                distancia = np.linalg.norm((actual[:2] + actual[2:] - anterior[:2] - anterior[2:]) / 2)
                limite = 1 if continuidad_estricta else max(3, round(fps * .55))
                limite_distancia = .35 if continuidad_estricta else 1.4
                if gap <= 0 or gap > limite or distancia > alto * limite_distancia:
                    yield tramo
                    tramo = []
            tramo.append(fila)
            anterior = actual
        if tramo:
            yield tramo


def completar_lecturas(tramo, numero, lecturas, leer):
    """Leer cuadros adicionales cercanos a la evidencia, como máximo seis."""
    if leer is None:
        return False
    muestras = set(lecturas)
    prioridad = sorted(tramo, key=lambda f: (
        min((abs(int(f['frame']) - i) // 12 for i in lecturas), default=0),
        -(float(f['y2']) - float(f['y1'])),
        -float(f.get('confianza') or 0),
    ))
    intentos = 0
    for fila in prioridad:
        frame = int(fila['frame'])
        if any(abs(frame - i) < 3 for i in muestras):
            continue
        muestras.add(frame)
        lectura = leer(fila)
        intentos += 1
        if lectura and lectura != numero:
            return False
        if lectura == numero:
            lecturas.add(frame)
            if len(lecturas) >= 3:
                return True
        if intentos == 6:
            break
    return False


def observaciones_refinadas(filas, metricas, elegido, fps, leer=None):
    propias = [f for f in filas if int(f['id']) == elegido]
    base = {int(f['frame']): f for f in propias}
    identidades = {(str(f['equipo_bloqueado']), str(f['dorsal_consenso'])) for f in propias
                   if verdadero(f.get('dorsal_verificado')) and f.get('dorsal_consenso')
                   and str(f['equipo_bloqueado']) in ('0', '1')}
    if len(identidades) != 1:
        return base, None
    equipo, numero = identidades.pop()
    cortes = sorted(int(f['frame']) for f in metricas if verdadero(f.get('cambio_de_plano')))
    ampliaciones = defaultdict(list)
    for tramo in tramos_por_pista(filas, cortes, fps):
        if all(int(f['frame']) in base for f in tramo):
            continue
        if any(str(f['equipo_bloqueado']) != equipo for f in tramo):
            continue
        if any(f.get('dorsal_lectura') not in (None, '', numero)
               or (verdadero(f.get('dorsal_verificado'))
                   and f.get('dorsal_consenso') not in (None, '', numero)) for f in tramo):
            continue
        verificado = any(verdadero(f.get('dorsal_verificado')) and f.get('dorsal_consenso') == numero
                         for f in tramo)
        lecturas = {int(f['frame']) for f in tramo if f.get('dorsal_lectura') == numero}
        if not verificado and len(lecturas) < 3:
            if not lecturas or not completar_lecturas(tramo, numero, lecturas, leer):
                continue
        for fila in tramo:
            frame = int(fila['frame'])
            if frame not in base:
                ampliaciones[frame].append(fila)
    base.update({i: fs[0] for i, fs in ampliaciones.items() if len(fs) == 1})
    return base, numero


def recuperar_por_dorsal(pistas, anclas, metricas, fps, numero, leer):
    """Busca dorsales por tramo local aunque todavía no exista un ID lógico."""
    if not numero or leer is None:
        return {}
    seleccion = next((f for f in anclas.values() if verdadero(f.get('dorsal_verificado'))
                      and f.get('dorsal_consenso') == numero), None)
    if seleccion is None:
        return {}
    equipo = str(seleccion['equipo_bloqueado'])
    cortes = sorted(int(f['frame']) for f in metricas if verdadero(f.get('cambio_de_plano'))
                    or verdadero(f.get('primer_plano')))
    candidaturas = defaultdict(list)
    for tramo in tramos_por_pista(pistas, cortes, fps, continuidad_estricta=True, incluir_solapes=True):
        aptos = [f for f in tramo if str(f.get('equipo_observado')) == equipo]
        if len(aptos) < 3 or len(aptos) < len(tramo) / 3:
            continue
        if any(str(f.get('equipo_observado')) in ('0', '1') and str(f['equipo_observado']) != equipo
               for f in tramo):
            continue
        faltantes = [f for f in tramo if int(f['frame']) not in anclas]
        if len(faltantes) < 3:
            continue
        # Una pista que contradice una caja confirmada no puede heredar su identidad.
        if any(int(f['frame']) in anclas and np.linalg.norm(
                caja(f) - caja(anclas[int(f['frame'])])) > .6 * (float(f['y2']) - float(f['y1']))
               for f in tramo):
            continue
        prioridad = sorted(aptos, key=lambda f: (float(f['y2']) - float(f['y1']),
                                                float(f.get('confianza') or 0)), reverse=True)
        muestras = []
        votos = []
        votos_limpios = set()
        while prioridad:
            if muestras and not votos:
                # Si no hubo lectura, probar otra vista del tramo antes de
                # gastar todo el presupuesto en cuadros casi idénticos.
                indice = max(range(len(prioridad)), key=lambda k: min(
                    abs(int(prioridad[k]['frame']) - i) for i in muestras))
            else:
                indice = 0
            f = prioridad.pop(indice)
            i = int(f['frame'])
            if any(abs(i - previo) < 3 for previo in muestras):
                continue
            muestras.append(i)
            texto = f.get('dorsal_lectura') or leer(f)
            parcial = texto and len(texto) < len(numero) and texto in numero
            if texto and texto != numero and not parcial:
                break
            if texto == numero:
                votos.append(i)
                if not verdadero(f.get('solape_parcial')):
                    votos_limpios.add(i)
                prioridad.sort(key=lambda otra: min(abs(int(otra['frame']) - v) for v in votos))
            if len(votos) >= 3 and votos_limpios:
                for candidata in faltantes:
                    j = int(candidata['frame'])
                    if (str(candidata.get('equipo_observado')) == equipo
                            and not verdadero(candidata.get('solape_parcial'))
                            and min(abs(j - v) for v in votos_limpios) <= round(1.5 * fps)):
                        candidatura = dict(candidata, id=seleccion['id'], equipo_bloqueado=equipo,
                                           origen='dorsal_pista_local')
                        if j in votos:
                            candidatura.update(dorsal_verificado=True, dorsal_consenso=numero)
                        candidaturas[j].append(candidatura)
                break
            if len(muestras) >= (10 if votos else 6):
                break
    return {i: opciones[0] for i, opciones in candidaturas.items() if len(opciones) == 1}


def confirmar_dorsal_recuperado(observaciones, leer, fps):
    """Busca una identidad en cajas limpias de la pista reanudada."""
    candidatas = [f for f in observaciones.values() if f.get('origen') == 'reanudacion_pista'
                  and str(f.get('equipo_observado')) == str(f['equipo_bloqueado'])]
    prioridad = sorted(candidatas, key=lambda f: float(f['y2']) - float(f['y1']), reverse=True)
    vistas = []
    votos = defaultdict(list)
    while prioridad and len(vistas) < 12:
        if vistas:
            prioridad.sort(key=lambda f: min(abs(int(f['frame']) - i) for i in vistas), reverse=True)
        fila = prioridad.pop(0)
        i = int(fila['frame'])
        if any(abs(i - j) < max(3, round(.12 * fps)) for j in vistas):
            continue
        vistas.append(i)
        numero = fila.get('dorsal_lectura') or leer(fila)
        if numero:
            votos[numero].append(i)
    if len(votos) != 1:
        return None
    numero, cuadros = next(iter(votos.items()))
    if len(cuadros) < 3:
        return None
    for i in cuadros:
        observaciones[i] = dict(observaciones[i], dorsal_consenso=numero, dorsal_verificado=True)
    return numero
