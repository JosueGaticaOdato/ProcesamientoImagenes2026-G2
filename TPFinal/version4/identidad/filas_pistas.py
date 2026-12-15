"""Formato compartido de las observaciones exportadas y sus coordenadas."""
import numpy as np


def fila_pista(frame, box, raw, confianza, equipo=None, ocluido=False, lectura=None,
               contradice_piernas=False):
    return dict(frame=frame, id_bytetrack=raw, confianza=confianza,
                equipo_observado=equipo, solape_parcial=ocluido, dorsal_lectura=lectura,
                contradice_perfil_piernas=contradice_piernas,
                **dict(zip(('x1', 'y1', 'x2', 'y2'), map(float, box))))


def coordenadas(fila):
    return np.array([float(fila[k]) for k in ('x1', 'y1', 'x2', 'y2')])
