"""Adapta el resultado YOLO a cajas locales y prepara recortes sin duplicados."""

from dataclasses import dataclass

import numpy as np

from deteccion.mascara_apariencia import estimar_fondo_hsv
from deteccion.perfil_piernas import color_zapatillas, perfil_piernas
from deteccion.regiones_apariencia import recortar_camiseta, recortes_persona, regiones_de_caja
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
    mascara_camiseta: np.ndarray | None = None
    mascaras_regiones: dict | None = None
    apariencia_dudosa: bool = False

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


def preparar_recortes(frame, cajas, plano, indice, seguimiento, filtrar, uniformes, azul_blanco,
                      *, segmentacion=None):
    pendientes = []
    if plano.cercano:
        return [], list(zip(cajas.coordenadas, cajas.confianzas)), 0
    if not len(cajas.coordenadas):
        return [], pendientes, 0

    equipos = equipos_para_supresion(frame, cajas.coordenadas, uniformes, azul_blanco)
    conservar = seguimiento.indices_sin_duplicados(cajas.coordenadas, cajas.confianzas, equipos)
    duplicados = len(cajas.ids) - len(conservar)
    solapes = solapamientos(cajas.coordenadas[conservar])
    mascaras, ambiguas = segmentacion if segmentacion is not None else ({}, set())
    recortes = []
    for posicion, i in enumerate(conservar):
        caja, raw_id, confianza = cajas.coordenadas[i], cajas.ids[i], float(cajas.confianzas[i])
        if not seguimiento.conocido(raw_id, caja, indice) and not filtrar(caja, frame, plano.cancha):
            continue
        camiseta = recortar_camiseta(frame, caja)
        if camiseta is None:
            pendientes.append((caja, confianza))
            continue
        solape = float(solapes[posicion].max(initial=0.))
        perfil = perfil_piernas(frame, caja) if solape <= .12 else None
        calzado = color_zapatillas(frame, caja) if solape <= .12 else None
        fondo = estimar_fondo_hsv(frame, caja, plano.cancha)
        regiones = recortes_persona(frame, caja, incluir_inferior=True)
        mascara = mascaras.get(i)
        torso = recortar_camiseta(mascara, caja) if mascara is not None else None
        if torso is not None and np.count_nonzero(torso) < .30 * torso.size:
            torso = None
        dudosa = i in ambiguas or (segmentacion is not None and torso is None and solape > .12)
        mascaras_regiones = (regiones_de_caja(mascara, caja, incluir_inferior=True)
                             if torso is not None else None)
        recortes.append(RecorteJugador(
            caja, raw_id, confianza, camiseta, regiones, solape,
            None if dudosa else perfil, None if dudosa else calzado, fondo, torso, mascaras_regiones, dudosa))
    return recortes, pendientes, duplicados
