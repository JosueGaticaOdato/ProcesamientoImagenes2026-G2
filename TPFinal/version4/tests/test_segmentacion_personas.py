"""Comprueba la correspondencia de máscaras y el aislamiento de color y textura."""

import unittest

import numpy as np

from deteccion.descriptor_apariencia import apariencia_camiseta
from deteccion.segmentacion_personas import alinear_mascaras


class SegmentacionPersonasTest(unittest.TestCase):
    def test_color_y_textura_no_cambian_al_sustituir_el_fondo(self):
        a = np.full((108, 74, 3), [30, 220, 40], np.uint8)
        b = np.full_like(a, [20, 30, 210])
        mascara = np.zeros(a.shape[:2], np.uint8)
        mascara[8:98, 19:53] = 1
        colores = np.indices(a.shape[:2])[0][mascara > 0] % 8
        a[mascara > 0] = b[mascara > 0] = np.column_stack((150 + colores * 5, colores, colores * 3))
        for original, cambiado in zip(apariencia_camiseta(a, mascara=mascara),
                                       apariencia_camiseta(b, mascara=mascara)):
            np.testing.assert_allclose(original, cambiado)
        self.assertFalse(np.allclose(apariencia_camiseta(a)[1], apariencia_camiseta(b)[1]))

    def test_mascaras_se_alinean_a_las_cajas_aunque_vengan_en_otro_orden(self):
        cajas = np.array([[5, 5, 35, 55], [50, 5, 80, 55]])
        mascaras = np.zeros((2, 60, 90), np.uint8)
        mascaras[0, 5:55, 55:75] = 1
        mascaras[1, 5:55, 10:30] = 1
        alineadas, ambiguas = alinear_mascaras(cajas, cajas[::-1], mascaras)
        self.assertFalse(ambiguas)
        np.testing.assert_array_equal(alineadas[0], mascaras[1])
        np.testing.assert_array_equal(alineadas[1], mascaras[0])

    def test_dos_cajas_no_comparten_una_sola_mascara(self):
        cajas = np.array([[5, 5, 35, 55], [6, 5, 36, 55]])
        mascaras = np.ones((1, 60, 45), np.uint8)
        alineadas, ambiguas = alinear_mascaras(cajas, cajas[:1], mascaras)
        self.assertFalse(alineadas)
        self.assertEqual(ambiguas, {0, 1})

    def test_solape_fuerte_entre_mascaras_se_marca_como_ambiguo(self):
        cajas = np.array([[5, 5, 45, 55], [30, 5, 70, 55]])
        mascaras = np.zeros((2, 60, 75), np.uint8)
        mascaras[0, 5:55, 5:45] = 1
        mascaras[1, 5:55, 30:70] = 1
        alineadas, ambiguas = alinear_mascaras(cajas, cajas, mascaras)
        self.assertFalse(alineadas)
        self.assertEqual(ambiguas, {0, 1})
