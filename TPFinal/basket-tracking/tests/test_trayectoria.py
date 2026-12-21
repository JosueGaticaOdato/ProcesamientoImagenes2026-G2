"""El dibujo puede completar huecos sin incorporar mediciones artificiales."""
import unittest
from unittest.mock import Mock

import numpy as np

from analitica.trayectoria import RecorridoCancha


class PruebasRecorrido(unittest.TestCase):
    def setUp(self):
        self.r = RecorridoCancha(10)
        self.r.trazar = Mock()
        self.posicion(0, 1.)
        self.posicion(1, 1.2)

    def posicion(self, frame, x):
        self.r.observar(frame, np.array([x, 5.]))

    def test_suavizado_y_hueco_solo_visuales(self):
        extremo = self.r.trazar.call_args.args[1]
        self.assertTrue(1 < extremo[0] < 1.2)
        self.r.observar(2, None)
        self.assertIsNone(self.r.anterior)
        self.posicion(3, 1.6)
        self.assertEqual(self.r.trazar.call_count, 2)
        np.testing.assert_array_equal(self.r.trazar.call_args.args[0], extremo)
        self.assertAlmostEqual(self.r.distancia_m, .2)
        self.assertEqual(self.r.intervalos_medidos, 1)
        self.assertEqual(self.r.ocupacion.sum(), 3)
        self.assertAlmostEqual(float(self.r.densidad.sum()), .3)

    def test_pausa_larga_y_cambio_de_plano(self):
        extremo = self.r.trazar.call_args.args[1]
        self.r.cortar()
        self.r.observar(2, None)
        self.posicion(200, 18.)
        self.assertEqual(self.r.trazar.call_count, 2)
        inicio, fin = self.r.trazar.call_args.args
        np.testing.assert_array_equal(inicio, extremo)
        np.testing.assert_array_equal(fin, [18., 5.])
        self.assertAlmostEqual(self.r.distancia_m, .2)

    def test_salto_solo_se_une_al_confirmarse(self):
        self.posicion(2, 12.)
        self.r.trazar.assert_called_once()
        self.posicion(3, 12.1)
        self.assertEqual(self.r.trazar.call_count, 2)
        self.assertEqual(self.r.intervalos_medidos, 1)

    def test_otro_jugador_empieza_sin_conexion(self):
        self.r.limpiar()
        self.posicion(2, 9.)
        self.r.trazar.assert_called_once()
        self.assertEqual(self.r.distancia_m, 0.)

    def test_flechas_solo_en_movimiento_continuo(self):
        self.r.flecha = Mock()
        for frame in range(2, 30):
            self.posicion(frame, 1.2 + .1 * (frame % 2))
        self.r.cortar()
        self.posicion(30, 10.)
        self.r.observar(31, None)
        self.posicion(32, 15.)
        self.r.flecha.assert_not_called()
        for paso in range(1, 13):
            self.posicion(32 + paso, 15. - .5 * paso)
        self.assertEqual(self.r.flecha.call_count, 2)
        for llamada in self.r.flecha.call_args_list:
            self.assertLess(llamada.args[1][0], 0)

    def test_marcadores_no_dejan_rastro(self):
        r = RecorridoCancha(10)
        for frame in range(3):
            r.observar(frame, np.array([5. + frame, 5.]))
            imagen = r.imagen()
            x, y = r.pixel(r.ultimo_visual)
            np.testing.assert_array_equal(imagen[y, x], r.rojo_ultimo)
        x, y = r.pixel((5., 5.))
        np.testing.assert_array_equal(imagen[y, x], r.verde_inicio)
        np.testing.assert_array_equal(imagen[y, x + 18], r.azul_recorrido)
        r.limpiar()
        np.testing.assert_array_equal(r.imagen(), r.lienzo)

    def test_linea_azul_sin_cortes(self):
        r = RecorridoCancha(30)
        r.observar(0, np.array([1., 5.]))
        r.observar(1, None)
        r.observar(75, np.array([10., 5.]))
        r.cortar()
        r.observar(76, np.array([20., 5.]))
        x, y = r.pixel((1., 5.))
        fin, _ = r.pixel((20., 5.))
        self.assertTrue(np.all(r.lienzo[y, x:fin + 1] == r.azul_recorrido))
        self.assertEqual(r.distancia_m, 0.)
