"""Comprueba que las señales de apariencia conservan estructura y color local."""

import unittest

import cv2
import numpy as np

from deteccion.color_apariencia import histograma_hs, momentos_hsv, paleta_hsv
from deteccion.descriptor_apariencia import apariencia_camiseta, descriptor_rapido, textura_lbp
from deteccion.mascara_apariencia import estimar_fondo_hsv, pesos_apariencia
from identidad.similitud_color import afinidad_bhattacharyya, diferencia_paletas


class AparienciaHSVTest(unittest.TestCase):
    def test_el_descriptor_distingue_los_mismos_colores_en_franjas_distintas(self):
        bgr = np.full((60, 30, 3), (40, 40, 235), np.uint8)
        bgr[30:] = (230, 50, 30)
        a, hist_a, _ = apariencia_camiseta(bgr)
        b, hist_b, _ = apariencia_camiseta(bgr[::-1].copy())
        np.testing.assert_allclose(hist_a, hist_b, atol=.01)
        self.assertLess(float(a @ b), .85)

    def test_el_fondo_parecido_al_piso_se_filtra_solo_en_la_periferia(self):
        piso = np.array([22, 100, 175], np.uint8)
        hsv = np.broadcast_to(piso, (100, 100, 3)).copy()
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        cancha = np.float32([[0, 0], [99, 0], [99, 99], [0, 99]])
        fondo = estimar_fondo_hsv(frame, (24, 8, 76, 74), cancha)
        self.assertIsNotNone(fondo)
        pesos = pesos_apariencia(hsv, fondo)
        self.assertEqual(pesos[50, 5], 0.)
        self.assertGreater(pesos[50, 50], .95)
        self.assertIsNone(estimar_fondo_hsv(frame, (24, 8, 76, 99), cancha))
        self.assertGreater(pesos_apariencia(hsv)[50, 5], 0.)

    def test_tono_rojo_circular_queda_cerca_del_cero(self):
        hsv = np.array([[[179, 220, 210], [1, 220, 210]]], np.uint8)
        pesos = np.ones((1, 2), np.float32)
        momentos = momentos_hsv(hsv, pesos)
        self.assertGreater(momentos[0], .99)
        self.assertAlmostEqual(momentos[1], 0., places=5)
        self.assertLess(momentos[2], .02)
        a = histograma_hs(hsv[:, :1], pesos[:, :1])
        b = histograma_hs(hsv[:, 1:], pesos[:, :1])
        self.assertGreater(afinidad_bhattacharyya(a, b), .90)

    def test_paleta_conserva_proporciones_y_no_depende_del_orden(self):
        hsv = np.full((40, 30, 3), (5, 230, 220), np.uint8)
        hsv[30:] = (112, 240, 200)
        pesos = np.ones(hsv.shape[:2], np.float32)
        a = paleta_hsv(hsv, pesos)
        self.assertEqual(a.shape, (2, 5))
        np.testing.assert_allclose(sorted(a[:, 0]), [.25, .75], atol=.04)
        self.assertAlmostEqual(diferencia_paletas(a, a[::-1].copy()), 0., places=6)
        hsv[:] = (60, 240, 190)
        b = paleta_hsv(hsv, pesos)
        self.assertGreater(diferencia_paletas(a, b), .20)

    def test_lbp_en_v_distingue_una_textura_de_una_superficie_lisa(self):
        lisa = np.full((18, 18), 100, np.uint8)
        rayada = lisa.copy()
        rayada[:, ::2] = 180
        pesos = np.ones(lisa.shape, np.float32)
        a = textura_lbp(lisa, pesos)
        b = textura_lbp(rayada, pesos)
        self.assertEqual(a[8], 1.)
        self.assertAlmostEqual(float(b.sum()), 1.)
        self.assertFalse(np.allclose(a, b))

    def test_una_parte_localizada_usa_un_tercio_del_vector(self):
        region = np.full((30, 30, 3), 120, np.uint8)
        espacial = descriptor_rapido(region)
        local = descriptor_rapido(region, franjas=1)
        self.assertEqual(espacial.size, 3 * local.size)
        self.assertAlmostEqual(float(np.linalg.norm(local)), 1., places=5)

    def test_recortes_chicos_producen_vectores_finitos_de_longitud_constante(self):
        chico = descriptor_rapido(np.full((1, 1, 3), 100, np.uint8))
        grande = descriptor_rapido(np.full((30, 30, 3), 100, np.uint8))
        self.assertEqual(chico.shape, grande.shape)
        self.assertTrue(np.isfinite(chico).all())


if __name__ == '__main__':
    unittest.main()
