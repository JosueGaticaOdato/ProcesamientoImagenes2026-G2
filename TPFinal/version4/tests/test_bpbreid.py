"""Verifica la evidencia por partes sin requerir el checkpoint de producción."""

import unittest

import numpy as np

from identidad.reidentificacion_bpbreid import similitud_partes


class DistanciaPartesTest(unittest.TestCase):
    def test_compara_solo_partes_visibles_en_ambas_imagenes(self):
        referencia = np.array([[1., 0.], [1., 0.], [1., 0.]])
        actual = np.array([[-1., 0.], [1., 0.], [1., 0.]])
        visibles = np.ones(3, dtype=bool)
        self.assertEqual(similitud_partes((referencia, visibles), (actual, np.array([False, True, True]))), 1.)
        self.assertIsNone(similitud_partes((referencia, visibles), (actual, np.array([False, True, False]))))
