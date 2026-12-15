"""Adapta el resultado YOLO a cajas locales y prepara recortes sin duplicados."""

from dataclasses import dataclass

import numpy as np

from deteccion.mascara_apariencia import estimar_fondo_hsv
from deteccion.perfil_piernas import color_zapatillas, perfil_piernas
from deteccion.regiones_apariencia import recortar_camiseta, recortes_persona
from equipos.uniformes_partido import clasificar_uniforme_azul_blanco


@dataclass
class CajasLocales:
    coordenadas: np.ndarray
    confianzas: np.ndarray
    ids: list[int]

    @classmethod
    def desde_resultado(cls, resultado):
        cajas = resultado.boxes
        if cajas is None:
            return cls(np.empty((0, 4)), np.empty(0), [])
        ids = cajas.id.int().cpu().tolist() if cajas.id is not None else list(range(-1, -len(cajas) - 1, -1))
        return cls(cajas.xyxy.cpu().numpy(), cajas.conf.cpu().numpy(), ids)


@dataclass
class RecorteJugador:
    caja: np.ndarray
    raw_id: int
    confianza: float
    camiseta: np.ndarray
    regiones: dict
    solape: float
    perfil_piernas: np.ndarray | None = None
    color_zapatillas: np.ndarray | None = None
    fondo_hsv: np.ndarray | None = None

    @property
    def ocluido(self):
        return self.solape > .20


def solapamientos(cajas):
    """IoU de cada par de cajas, con diagonal cero."""
    lados = np.maximum(0, np.minimum(cajas[:, None, 2:], cajas[None, :, 2:]) -
                       np.maximum(cajas[:, None, :2], cajas[None, :, :2]))
    intersecciones = np.prod(lados, axis=2)
    areas = np.prod(cajas[:, 2:] - cajas[:, :2], axis=1)
    iou = intersecciones / np.maximum(areas[:, None] + areas[None, :] - intersecciones, 1e-8)
    np.fill_diagonal(iou, 0)
    return iou


def equipos_para_supresion(frame, cajas, uniformes, azul_blanco):
    """Protege cajas superpuestas cuando hay evidencia de equipos distintos."""
    if azul_blanco:
        camisetas = [recortar_camiseta(frame, caja) for caja in cajas]
        return [clasificar_uniforme_azul_blanco(c) if c is not None else None for c in camisetas]
    if uniformes.centros is None:
        return None
    clasificaciones = (uniformes.clasificar(recortar_camiseta(frame, caja)) for caja in cajas)
    return [equipo if fuerte else None for equipo, fuerte in clasificaciones]


def preparar_recortes(frame, cajas, plano, indice, seguimiento, filtrar, uniformes, azul_blanco, *, descartes=None):
    pendientes = []
    if plano.cercano:
        if descartes is not None:
            descartes.update((raw, 'primer_plano') for raw in cajas.ids)
        return [], list(zip(cajas.coordenadas, cajas.confianzas)), 0
    if not len(cajas.coordenadas):
        return [], pendientes, 0

    equipos = equipos_para_supresion(frame, cajas.coordenadas, uniformes, azul_blanco)
    conservar = seguimiento.indices_sin_duplicados(cajas.coordenadas, cajas.confianzas, equipos)
    duplicados = len(cajas.ids) - len(conservar)
    if descartes is not None:
        indices = set(conservar)
        descartes.update((raw, 'duplicada') for i, raw in enumerate(cajas.ids) if i not in indices)
    solapes = solapamientos(cajas.coordenadas[conservar])
    recortes = []
    for posicion, i in enumerate(conservar):
        caja, raw_id, confianza = cajas.coordenadas[i], cajas.ids[i], float(cajas.confianzas[i])
        if not seguimiento.conocido(raw_id, caja, indice) and not filtrar(caja, frame, plano.cancha):
            if descartes is not None:
                descartes[raw_id] = 'filtro_jugador'
            continue
        camiseta = recortar_camiseta(frame, caja)
        if camiseta is None:
            if descartes is not None:
                descartes[raw_id] = 'sin_camiseta'
            pendientes.append((caja, confianza))
            continue
        solape = float(solapes[posicion].max(initial=0.))
        perfil = perfil_piernas(frame, caja) if solape <= .12 else None
        calzado = color_zapatillas(frame, caja) if solape <= .12 else None
        fondo = estimar_fondo_hsv(frame, caja, plano.cancha)
        recortes.append(RecorteJugador(
            caja, raw_id, confianza, camiseta, recortes_persona(frame, caja, incluir_inferior=True),
            solape, perfil, calzado, fondo))
    return recortes, pendientes, duplicados
