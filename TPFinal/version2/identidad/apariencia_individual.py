"""Compara observaciones limpias del jugador en el modo individual."""

from dataclasses import dataclass, field

import numpy as np


# La camiseta ya se compara por separado. Las piernas y el calzado ayudan
# a distinguir compañeros sin depender de una sola región.
PESOS_REGIONES = {'shorts': .40, 'short_lateral': .15, 'medias': .20, 'zapatillas': .25}
PESOS_POSE = {'torso': .34, 'cabeza': .10, 'short': .20, 'media': .16, 'zapatilla': .20}


@dataclass(frozen=True)
class VistaApariencia:
    camiseta: np.ndarray
    histograma: np.ndarray
    partes: dict
    reid: np.ndarray | None
    pose: dict = field(default_factory=dict)

    @classmethod
    def desde_deteccion(cls, deteccion, frame):
        return cls(deteccion['vector'], deteccion['histograma'], deteccion['partes'],
                   deteccion['reid'] if deteccion.get('reid_frame') == frame else None,
                   deteccion.get('pose', {}))


@dataclass(frozen=True)
class Comparacion:
    apariencia: float
    reid: float | None
    regiones: int
    detalle_inferior: float | None
    partes_pose: int = 0

    @property
    def puntaje(self):
        if self.reid is None:
            return self.apariencia
        return .77 * self.reid + .23 * self.apariencia


def comparar_pose(referencia, actual):
    """Compara el mismo lado anatómico y renormaliza según visibilidad compartida."""
    total = suma = inferior = peso_inferior = 0.
    grupos = set()
    comunes = 0
    for nombre, (vector, calidad) in referencia.items():
        if nombre not in actual:
            continue
        otro, confianza = actual[nombre]
        grupo = nombre.split('_')[0]
        peso = PESOS_POSE[grupo] * min(calidad, confianza)
        if '_' in nombre:
            peso *= .5
        afinidad = float(vector @ otro)
        total += peso
        suma += peso * afinidad
        grupos.add(grupo)
        comunes += 1
        if grupo in ('media', 'zapatilla'):
            inferior += peso * afinidad
            peso_inferior += peso
    if total < .20 or len(grupos) < 2:
        return None
    detalle = inferior / peso_inferior if peso_inferior >= .10 else None
    return suma / total, total, detalle, comunes, len(grupos - {'torso', 'cabeza'})


def comparar(referencia, actual):
    """Una región ausente queda fuera del promedio y no vota en contra."""
    color = float(np.sqrt(referencia.histograma * actual.histograma).sum())
    camiseta = float(referencia.camiseta @ actual.camiseta)
    regiones = [nombre for nombre in PESOS_REGIONES
                if nombre in referencia.partes and nombre in actual.partes]
    pesos = sum(PESOS_REGIONES[nombre] for nombre in regiones)
    textura = sum(PESOS_REGIONES[nombre] * float(referencia.partes[nombre] @ actual.partes[nombre])
                  for nombre in regiones)
    apariencia = (.40 * color + .35 * camiseta + .25 * textura) / (.75 + .25 * pesos)
    detalle = textura / pesos if len(regiones) >= 2 and {'medias', 'zapatillas'}.intersection(regiones) else None
    profundo = (float(referencia.reid @ actual.reid)
                if referencia.reid is not None and actual.reid is not None else None)
    pose = comparar_pose(referencia.pose, actual.pose)
    if pose is not None:
        similitud, soporte, detalle, comunes, inferiores = pose
        # Las regiones fijas de piernas dejan de votar cuando hay postura.
        # La camiseta clásica mantiene una referencia si el torso es visible.
        if 'torso' in referencia.pose and 'torso' in actual.pose:
            peso = min(.85, .40 + .55 * soporte)
            similitud = peso * similitud + (1. - peso) * (.55 * color + .45 * camiseta)
        return Comparacion(similitud, profundo, inferiores, detalle, comunes)
    return Comparacion(apariencia, profundo, len(regiones), detalle)
