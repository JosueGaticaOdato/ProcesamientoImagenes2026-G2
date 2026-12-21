"""Regresiones del paneo y separación entre dibujo, medición e identidad."""
import json
from pathlib import Path
import unittest

import numpy as np

from cancha.homografia import CalibracionCancha
from cancha.minimapa import CalibracionMapa
from interfaz.vista_individual import VistaIndividual


class PruebasMapa(unittest.TestCase):
    def setUp(self):
        ruta = Path(__file__).resolve().parents[1] / 'referencias_cancha.json'
        self.refs = next(iter(json.loads(ruta.read_text(encoding='utf-8')).values()))
        self.mapa = CalibracionMapa(self.refs[0]['minimapa'])

    def test_pie_en_lateral_se_acepta_pero_en_marcador_no(self):
        def proyectar(x):
            return self.mapa.proyectar(22., [x-20, 700, x+20, 976], (1080, 1920),
                                       None, None, 0.)
        self.assertIsNotNone(proyectar(230))
        self.assertIsNone(proyectar(700))

    def test_anclas_sin_extrapolacion_temporal(self):
        self.assertIsNone(self.mapa.matriz_en(19.9))
        self.assertIsNone(self.mapa.matriz_en(25.1))
        self.assertIsNotNone(self.mapa.matriz_en(21.))
        self.mapa.ultimo_corte = 20.9
        self.assertIsNone(self.mapa.matriz_en(21.))
        self.assertIsNotNone(self.mapa.matriz_en(21.5))

    def test_extension_requiere_proximidad_y_movimiento_compatible(self):
        zona = np.float32([[100, 50], [450, 50], [450, 230], [100, 230]])
        calibracion = CalibracionCancha(np.diag([.02, .02, 1]), zona, zona)
        def proyectar(x, anterior):
            return self.mapa.proyectar(10., [x-10, 50, x+10, 100], (540, 960),
                                       calibracion, anterior, .05)
        self.assertIsNotNone(proyectar(460, np.array([9., 2.])))
        self.assertIsNone(proyectar(460, np.array([1., 2.])))
        self.assertIsNone(proyectar(650, np.array([13., 2.])))

    def test_ultima_posicion_solo_se_dibuja(self):
        vista = VistaIndividual(30, referencias=self.refs, procesar_sin_vista=True)
        vista.id = vista.pista = 13
        vista.frame = np.zeros((1080, 1920, 3), np.uint8)
        vista.visibles = [dict(jugador_id=13, box=[197., 451., 281., 638.])]
        vista.calibracion_actual = None
        vista.calibrar_al_seleccionar = vista.plano_cercano = False
        self.assertIsNone(vista.registrar(749))
        self.assertEqual(vista.recorrido.frame_visual, 749)
        self.assertEqual(vista.recorrido.cuadros_con_posicion, 0)
        self.assertIsNone(vista.recorrido.anterior)
        self.assertEqual(vista.recorrido.densidad.sum(), 0.)

    def test_paneo_con_medicion_conserva_el_punto_de_identidad(self):
        vista = VistaIndividual(30, referencias=self.refs, procesar_sin_vista=True)
        vista.id = vista.pista = 13
        vista.frame = np.zeros((1080, 1920, 3), np.uint8)
        vista.visibles = [dict(jugador_id=13, box=[200., 500., 266., 799.])]
        vista.calibrar_al_seleccionar = vista.plano_cercano = False
        zona = np.float32([[0, 0], [1920, 0], [1920, 1080], [0, 1080]])
        vista.calibracion_actual = CalibracionCancha(np.diag([.01, .01, 1]), zona)
        punto = vista.registrar(720)
        np.testing.assert_allclose(punto, [2.33, 7.99])
        np.testing.assert_array_equal(vista.recorrido.anterior[1], punto)
        self.assertEqual(vista.recorrido.cuadros_con_posicion, 1)
        self.assertGreater(vista.recorrido.posicion_visual[0], 14.)
        # Un salto visual excesivo no debe reactivar el dibujo de la otra matriz.
        vista.visibles[0]['box'] = [200., 400., 266., 755.]
        punto = vista.registrar(721)
        np.testing.assert_allclose(punto, [2.33, 7.55])
        self.assertEqual(vista.recorrido.frame_visual, 720)
        self.assertEqual(vista.recorrido.cuadros_con_posicion, 2)
