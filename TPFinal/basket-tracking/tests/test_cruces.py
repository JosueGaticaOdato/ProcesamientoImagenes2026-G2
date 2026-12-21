"""Regresiones de identidad individual sin cargar modelos ni videos."""

import unittest

import numpy as np

from identidad.seguimiento_individual import Candidato, SeguimientoIndividual
from identidad.apariencia_individual import VistaApariencia
from identidad.vistas_recientes import VistasRecientes
from identidad.seguimiento_jugadores import SeguimientoJugadores
from equipos.uniformes import UniformesVideo
from equipos.verificacion_torso import PerfilTorso
from deteccion.lector_dorsal import LectorDorsal


def deteccion(raw, x, equipo=0):
    return dict(raw_id=raw, box=np.array([x, 100., x+40., 250.]), equipo=equipo,
                equipo_fuerte=True, confianza=.9, solape=0., ocluido=False,
                vector=np.ones(1), histograma=np.ones(1), partes={})


class CruceIndividual(unittest.TestCase):
    def setUp(self):
        self.s = SeguimientoIndividual(30, False)
        self.dim = (1080, 1920)
        self.s.seleccionar(dict(jugador_id=13, equipo=0), deteccion(1, 500), 0, self.dim)

    def cuadro(self, frame, *personas):
        self.s.preparar_cuadro(None, False)
        return self.s.actualizar(list(personas), frame, self.dim)

    def test_companero_no_gana_por_dorsal_erroneo(self):
        for i in (1, 2):
            self.cuadro(i, deteccion(1, 500), deteccion(6, 600), deteccion(7, 700, 1))
        self.assertTrue(self.s.coexistencia.conocida(6, 2))
        self.assertFalse(self.s.coexistencia.conocida(7, 2))
        self.s.dorsal = '8'
        otro = dict(deteccion(6, 560), dorsal='8', dorsal_verificado=True, dorsal_lectura='8')
        self.assertIsNone(self.cuadro(3, otro))
        self.assertIn('6=coexistencia', self.s.evidencia['rechazos'])

    def test_torso_aislado_no_aprende_ni_tolera_persistencia(self):
        self.s.torso.referencia = PerfilTorso(np.array([180., 128., 128.]), np.array([1., 0.]), 1., 0., 'pose')
        oscuro = PerfilTorso(np.array([40., 128., 128.]), np.array([0., 1.]), 0., 1., 'pose')
        d = dict(deteccion(1, 500), perfil_torso=oscuro)
        self.assertIsNotNone(self.cuadro(1, d.copy()))
        self.assertTrue(self.s.evidencia['torso_aislado'])
        self.assertFalse(self.s.confianza.aprender)
        self.assertIsNone(self.cuadro(2, d.copy()))
        self.assertEqual(self.s.torso.bloqueado, 1)

    def test_torso_aislado_no_permite_otro_equipo(self):
        self.s.torso.referencia = PerfilTorso(np.array([180., 128., 128.]), np.array([1., 0.]), 1., 0., 'pose')
        rival = PerfilTorso(np.array([40., 128., 128.]), np.array([0., 1.]), 0., 1., 'pose')
        self.assertIsNone(self.cuadro(1, dict(deteccion(1, 500, 1), perfil_torso=rival)))

    def test_perfiles_independientes_y_ordenados(self):
        colores = [[l, 128, 128] for l in [150, 200, 210, 170, 155, 195, 40, 41, 42, 43, 44, 45]]
        u = UniformesVideo.aprender(colores)
        oscuro, claro = u.perfiles[0], u.perfiles[1]
        self.assertTrue(oscuro.oscuro)
        self.assertFalse(claro.oscuro)
        self.assertGreater(claro.tolerancia_luz, oscuro.tolerancia_luz)
        self.assertTrue(claro.compatible(np.array([152, 128, 128]), oscuro.centro))
        self.assertFalse(claro.compatible(oscuro.centro, oscuro.centro))
        self.assertEqual(UniformesVideo.aprender(colores[:4]).perfiles, {})

    def test_ocr_solo_invierte_segundo_intento_oscuro(self):
        u = UniformesVideo.aprender([[40, 128, 128], [190, 128, 128]] * 8)
        lector = LectorDorsal(activo=False)
        lector.reader = object()
        intentos = []
        lector.leer_easyocr = lambda imagen: intentos.append(imagen)
        recorte = np.full((60, 45, 3), 48, dtype=np.uint8)
        for equipo in (0, 1):
            lector.leer_individual(recorte, u.perfiles[equipo])
        self.assertEqual(len(intentos), 4)
        np.testing.assert_array_equal(intentos[0], intentos[2])
        np.testing.assert_array_equal(intentos[1], 255 - intentos[3])

    def test_calibracion_exige_companeros_simultaneos(self):
        memoria = self.s.companeros
        ancla = VistaApariencia.desde_deteccion(
            dict(deteccion(1, 100), reid=np.ones(1), reid_frame=0), 0)
        def observar(raw, frame):
            d = dict(deteccion(raw, raw * 100), reid_frame=frame, reid=np.ones(1))
            memoria.recordar(d, frame)
        for i in (1, 8):
            observar(2, i)
            observar(3, i + 10)
        self.assertEqual(memoria.calibrar(ancla), (.80, 0.))
        for i in (22, 29):
            observar(2, i)
            observar(3, i)
        self.assertEqual(memoria.calibrar(ancla), (.84, 0.))

    def test_recuperacion_provisional_no_aprende_companeros(self):
        self.s.aceptar(deteccion(6, 500), 2, self.dim, 'kalman')
        for i in (3, 4):
            self.cuadro(i, deteccion(6, 500), deteccion(7, 700))
        self.assertTrue(self.s.estabilizando)
        self.assertFalse(self.s.coexistencia.conocida(7, 4))

    def test_giro_exige_tres_observaciones_y_conserva_el_clic(self):
        # Los descriptores de la espalda y del perfil difieren. La única
        # referencia duradera debe seguir siendo la del primer cuadro.
        self.s.reid_activo = True
        def vista(raw, frame, frontal=False):
            vector = np.array([1., 0.]) if frontal else np.array([.60, .80])
            return dict(deteccion(raw, 500), vector=vector, histograma=vector**2,
                        partes={'shorts': vector, 'medias': vector},
                        reid=vector, reid_frame=frame)

        self.s.seleccionar(dict(jugador_id=13, equipo=0), vista(1, 0, True), 0, self.dim)
        ancla = self.s.ancla
        for i in range(1, 31):
            self.cuadro(i, vista(1, i))
            if i == 20:
                self.assertFalse(self.s.recientes.vistas)
        self.assertGreaterEqual(len(self.s.recientes.vistas), 2)
        self.cuadro(31, dict(vista(1, 31), solape=.5, ocluido=True))
        self.assertIsNone(self.cuadro(32, vista(8, 32)))
        self.assertTrue(self.s.evidencia['respaldo_giro'])
        self.assertIsNone(self.cuadro(33, vista(8, 33, True)))
        self.assertEqual(self.cuadro(34, vista(8, 34, True))['raw_id'], 8)
        self.assertTrue(self.s.evidencia['respaldo_giro'])
        self.assertIs(self.s.ancla, ancla)
        self.s.preparar_cuadro(None, True)
        self.assertFalse(self.s.recientes.vistas)
        self.assertFalse(self.s.provisionales.vistas)

    def test_osnet_en_cache_no_crea_referencias(self):
        self.s.reid_activo = True
        d = dict(deteccion(1, 500), reid=np.ones(1), reid_frame=0)
        for i in range(1, 32):
            self.cuadro(i, d.copy())
        self.assertFalse(self.s.recientes.vistas)
        self.assertIsNone(VistaApariencia.desde_deteccion(d, 31).reid)

    def test_dorsal_en_dos_tramos_independientes(self):
        self.s.confianza.historial.extend([(.72, .78)] * 10)
        self.s.racha_limpia = 24
        lectura = dict(deteccion(1, 500), dorsal_lectura='8')
        for frame in (24, 28, 32, 36):
            self.s.observar_dorsal_estable(lectura, frame)
        self.assertEqual(self.s.dorsal_reserva, '8')
        self.assertIsNone(self.s.dorsal)
        candidata = dict(deteccion(9, 500), dorsal_lectura='8', dorsal='8', dorsal_verificado=True)
        self.assertIsNone(self.cuadro(90, candidata.copy()))
        self.assertIsNone(self.cuadro(94, candidata.copy()))
        resultado = self.cuadro(98, candidata.copy())
        self.assertEqual((resultado['raw_id'], self.s.dorsal, self.s.fuente), (9, '8', 'dorsal'))

    def test_dorsal_ambiguo_o_corte_no_confirman(self):
        self.s.dorsal_reserva = '8'
        for frame in (90, 94, 98):
            candidatas = [dict(deteccion(raw, x), dorsal_lectura='8', dorsal='8',
                               dorsal_verificado=True) for raw, x in ((6, 500), (7, 700))]
            self.assertIsNone(self.cuadro(frame, *candidatas))
        self.assertIsNone(self.s.dorsal)
        self.s.preparar_cuadro(None, True)
        self.assertIsNone(self.s.dorsal_reserva)
        self.assertFalse(self.s.lecturas_retorno)

    def test_ocr_aislado_no_corta_una_caja_estable(self):
        self.s.dorsal = '8'
        correcto = dict(deteccion(1, 500), dorsal_lectura='8', dorsal='8', dorsal_verificado=True)
        self.cuadro(1, correcto)
        for i in (2, 3, 4):
            self.cuadro(i, deteccion(1, 500))
        error = dict(deteccion(1, 501), dorsal_lectura='6')
        self.assertEqual(self.cuadro(5, error.copy())['dorsal'], '8')
        self.assertFalse(self.s.confianza.aprender)
        self.assertIsNone(self.cuadro(6, error.copy()))

    def test_vistas_caducan_y_no_se_mezclan_entre_ids(self):
        memoria = VistasRecientes(30)
        v = np.array([1., 0.])
        vista = VistaApariencia(v, v, {'shorts': v}, v)
        memoria.registrar(vista, 0, 1)
        memoria.registrar(vista, 1, 1)
        self.assertIsNone(memoria.comparar(vista, 2))
        memoria.registrar(vista, 5, 1)
        copia = memoria.copia()
        memoria.registrar(vista, 10, 2)
        self.assertIsNone(memoria.comparar(vista, 11))
        self.assertIsNotNone(copia.comparar(vista, 11))
        self.assertIsNone(copia.comparar(vista, 87))

    def test_dos_vistas_incompatibles_no_respaldan_un_giro(self):
        memoria = VistasRecientes(30)
        v = np.array([1., 0.])
        a = VistaApariencia(v, v, {'shorts': v}, v)
        b = VistaApariencia(v, v, {'shorts': v}, np.array([0., 1.]))
        memoria.registrar(a, 0, 1)
        memoria.registrar(b, 6, 1)
        self.assertIsNone(memoria.comparar(a, 10))

    def test_ausencia_y_corte_liberan_pistas(self):
        for i in (1, 2):
            self.cuadro(i, deteccion(1, 500), deteccion(6, 600), deteccion(7, 700))
        self.s.coexistencia.actualizar([deteccion(7, 700)], 14)
        self.s.coexistencia.actualizar([deteccion(7, 700)], 15)
        self.assertFalse(self.s.coexistencia.conocida(6, 15))
        self.assertTrue(self.s.coexistencia.conocida(7, 15))
        self.s.preparar_cuadro(None, True)
        self.assertFalse(self.s.coexistencia.conocida(7, 15))

    def test_votos_heredados_y_reid_debil(self):
        p = Candidato(187, 388, deteccion(187, 500)['box'], inicio_id=388)
        p.muestras.extend([(387, .9, True), (388, .9, True)])
        self.assertEqual((p.votos, p.votos_propios), (2, 1))
        self.assertEqual(self.s.criterio_votos(p, True, False, False, .57)[0], 3)
        self.assertEqual(self.s.criterio_votos(p, True, False, True, .81)[0], 2)

    def test_busqueda_larga_sin_dorsal(self):
        # Pista 238, cuadros 492, 494 y 496. Incluso suponiendo apariencia
        # perfecta, la comparación ponderada no respalda esa transferencia.
        for valor in (.7699709177, .7863033563, .7834375292):
            self.assertFalse(self.s.voto_reid_lejano(valor, 1., .90, False, 1., False))
        self.assertTrue(self.s.voto_reid_lejano(.81, .75, .79, False, 1., False))
        self.assertTrue(self.s.voto_reid_lejano(.79, .75, .79, False, 1., True))
        self.assertFalse(self.s.voto_reid_lejano(.90, .85, .65, False, 1., True))

    def test_ausencia_larga_con_dorsal_confirmado(self):
        for numero in ('7', '23', '0'):
            with self.subTest(numero=numero):
                self.s.dorsal = numero
                inicio = self.s.ultimo_frame + 154
                for frame in range(inicio, inicio + 6):
                    self.assertIsNone(self.cuadro(frame, deteccion(218, 500)))
                ajeno = dict(deteccion(218, 500), dorsal_repetido='14')
                propio = dict(deteccion(219, 650), dorsal=numero, dorsal_verificado=True,
                              dorsal_lectura=numero)
                resultado = self.cuadro(inicio + 6, ajeno, propio)
                self.assertEqual(resultado['raw_id'], 219)
                self.assertEqual(self.s.fuente, 'dorsal')


class IdentidadGrupal(unittest.TestCase):
    def test_mismo_numero_en_ambos_equipos(self):
        s = SeguimientoJugadores(fps=30)
        def jugadores():
            return [dict(deteccion(raw, x, equipo), dorsal='23', dorsal_verificado=True)
                    for raw, x, equipo in ((1, 100, 0), (2, 700, 1))]
        for frame in range(10):
            visibles = s.actualizar(jugadores(), frame)
        ids = {d['equipo']: d['jugador_id'] for d in visibles}
        self.assertEqual(len(set(ids.values())), 2)
        self.assertFalse(s.actualizar([deteccion(1, 100)], 120))
        s.cambio_de_plano()
        nuevos = jugadores()
        nuevos[0]['raw_id'], nuevos[1]['raw_id'] = 2, 1
        visibles = s.actualizar(nuevos[::-1], 121)
        self.assertEqual({d['equipo']: d['jugador_id'] for d in visibles}, ids)
        self.assertEqual(len(visibles), 2)

    def test_fusion_no_ignora_osnet_ni_el_tiempo_real(self):
        s = SeguimientoJugadores(memoria=10, fps=2)
        t = dict(id=1, equipo=0, dorsal_fijo='10', historia=[dict(deteccion(1, 100), frame=0)],
                 anclas=[np.array([1., 0.])])
        s.tracks = [t]
        d = dict(deteccion(2, 100), frame=7, reid=np.array([0., 1.]))
        self.assertGreater(s.costo_reidentificacion(t, dict(historia=[d]), 0), 1)
        d.update(dorsal='10', dorsal_verificado=True)
        self.assertIsNone(s.recuperar(dict(historia=[d]), 0, 7))
