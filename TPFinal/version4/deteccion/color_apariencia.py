"""Estadísticos HSV y paletas compactas para comparar recortes entre cuadros."""

from functools import lru_cache

import cv2
import numpy as np


ANGULOS = np.arange(180, dtype=np.float32) * (np.pi / 90.)
COS_TONO = np.cos(ANGULOS)
SEN_TONO = np.sin(ANGULOS)
VALORES_SV = np.arange(256, dtype=np.float32) / 255.


@lru_cache(maxsize=8)
def tablas_histograma(bins):
    h = np.arange(180, dtype=np.float32) * (bins[0] / 180.)
    base = h.astype(np.int32)
    s = np.arange(256, dtype=np.int32) * bins[1] // 256
    return base * bins[1], ((base + 1) % bins[0]) * bins[1], h - base, s


def histograma_hs(hsv, pesos, bins=(12, 4)):
    base, siguiente, fraccion, saturacion = tablas_histograma(bins)
    h, s = hsv[..., 0], saturacion[hsv[..., 1]]
    peso_siguiente = pesos * fraccion[h]
    minimo = bins[0] * bins[1]
    cuenta = np.bincount((base[h] + s).ravel(), weights=(pesos - peso_siguiente).ravel(), minlength=minimo)
    cuenta += np.bincount((siguiente[h] + s).ravel(), weights=peso_siguiente.ravel(), minlength=minimo)
    return (cuenta / max(float(cuenta.sum()), 1e-8)).astype(np.float32)


def histograma_ponderado(indices, pesos, bins):
    cuenta = np.bincount(indices.ravel(), weights=pesos.ravel(), minlength=bins).astype(np.float32)
    return cuenta / max(float(cuenta.sum()), 1e-8)


def momentos_centrales(valores, pesos):
    """Media, desvío y asimetría con pesos. Opera sobre columnas o una sola señal."""
    peso = pesos / max(float(pesos.sum()), 1e-8)
    media = np.sum(peso * valores, axis=0)
    centrados = valores - media
    cuadrados_ponderados = peso * centrados * centrados
    desviacion = np.sqrt(np.sum(cuadrados_ponderados, axis=0))
    asimetria = np.sum(cuadrados_ponderados * centrados, axis=0) / np.maximum(desviacion, .03) ** 3
    return media, desviacion, np.clip(asimetria / 3., -1., 1.)


def momentos_hsv(hsv, pesos):
    """H circular. S y V usan media, desvío y asimetría convencionales."""
    pixeles = hsv.reshape(-1, 3)
    peso = pesos.ravel()
    sv = VALORES_SV[pixeles[:, 1:]]
    media, desviacion, asimetria = momentos_centrales(sv, peso[:, None])

    tono = pixeles[:, 0]
    peso_h = peso * sv[:, 0]
    magnitud = float(peso_h.sum())
    promedio = np.zeros(2, dtype=np.float32)
    dispersion_h, asimetria_h = 0., 0.
    if magnitud > .015 * peso.sum():
        promedio = np.array([peso_h @ COS_TONO[tono], peso_h @ SEN_TONO[tono]]) / magnitud
        centro = np.arctan2(promedio[1], promedio[0])
        residuos = ((ANGULOS[tono] - centro + np.pi) % (2. * np.pi) - np.pi) / np.pi
        _, dispersion_h, asimetria_h = momentos_centrales(residuos, peso_h)
    return np.r_[promedio, dispersion_h, asimetria_h, media, desviacion, asimetria].astype(np.float32)


def paleta_hsv(hsv, pesos, max_muestras=96):
    """Cuantiza dos colores en HSV circular y conserva la proporción de cada grupo."""
    pixeles = hsv[pesos >= .55]
    if len(pixeles) < 12:
        return None
    pixeles = pixeles[np.linspace(0, len(pixeles) - 1, min(max_muestras, len(pixeles))).astype(int)]
    h = pixeles[:, 0]
    s, v = VALORES_SV[pixeles[:, 1:]].T
    colores = np.column_stack((s * COS_TONO[h], s * SEN_TONO[h], s, v))
    inicio = int(np.argmax(np.sum((colores - colores.mean(axis=0)) ** 2, axis=1)))
    distancias = np.sum((colores - colores[inicio]) ** 2, axis=1)
    otro = int(np.argmax(distancias))
    if distancias[otro] < .025:
        return np.column_stack((np.ones(1, dtype=np.float32), colores.mean(axis=0, keepdims=True)))

    # Semillas deterministas, incluyendo ambas modas aunque un color tenga pocos píxeles.
    segundo = np.sum((colores - colores[otro]) ** 2, axis=1)
    etiquetas = (segundo < distancias).astype(np.int32)
    criterio = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 12, .015)
    _, etiquetas, centros = cv2.kmeans(colores, 2, etiquetas, criterio, 1, cv2.KMEANS_USE_INITIAL_LABELS)
    proporciones = np.bincount(etiquetas.ravel(), minlength=2).astype(np.float32) / len(colores)
    return np.column_stack((proporciones, centros))
