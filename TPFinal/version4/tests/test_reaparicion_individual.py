"""Regresiones de continuidad, ambigüedad y vida útil de la evidencia."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from identidad.evidencia import EvidenciaVisual
from identidad.seguimiento_jugadores import SeguimientoJugadores
from video.refinado_individual import refinar_exportacion


def deteccion(frame, raw=4, similitud=1., solape=0., fresca=True, dorsal=None):
    return dict(
        box=np.array([20., 20., 65., 120.]), raw_id=raw, equipo=0, equipo_fuerte=True,
        confianza=.95, vector=np.ones(1), histograma=np.ones(1),
        partes={'cuerpo': np.ones(1), 'shorts': np.ones(1)},
        reid=np.array([similitud, np.sqrt(1. - similitud ** 2)]),
        reid_frame=frame if fresca else frame - 1,
        solape=solape, ocluido=solape > .20, dorsal=dorsal, dorsal_verificado=dorsal is not None)


class ReaparicionIndividualTest(unittest.TestCase):
    def setUp(self):
        self.seguimiento = SeguimientoJugadores(proteger_individual=True)
        self.seguimiento.actualizar([deteccion(0)], 0, permitir_seleccion=True)
        clave = self.seguimiento.seleccionables_pendientes()[0]['clave_pendiente']
        jugador = self.seguimiento.confirmar_pendiente(clave)
        self.elegido = jugador['jugador_id']
        self.seguimiento.id_prioritario = self.elegido

    def visibles(self, frame, *detecciones):
        return [j for j in self.seguimiento.actualizar(detecciones, frame)
                if j['jugador_id'] == self.elegido]

    def test_pierde_el_id_local_y_reanuda_al_mismo_jugador_tras_tres_vistas(self):
        self.assertTrue(self.visibles(1, deteccion(1)))
        self.assertFalse(self.visibles(2, deteccion(2, solape=.16), deteccion(2, raw=9, similitud=.70)))
        for frame in (3, 4, 5):
            self.assertFalse(self.visibles(frame, deteccion(frame, similitud=.66)))
        for frame in (6, 7):
            self.assertFalse(self.visibles(frame, deteccion(frame, raw=9)))
        self.assertEqual(self.visibles(8, deteccion(8, raw=9))[0]['raw_id'], 9)
        self.assertTrue(self.visibles(9, deteccion(9, raw=9)))

    def test_giro_sin_cruce_conserva_la_continuidad_de_la_caja(self):
        self.assertTrue(self.visibles(1, deteccion(1, similitud=.70)))
        self.assertFalse(self.visibles(2, deteccion(2, solape=.16, similitud=.70), deteccion(2, raw=9, similitud=.70)))
        self.assertFalse(self.visibles(3, deteccion(3, similitud=.70)))

    def test_cambio_de_postura_aislado_no_se_toma_como_perdida(self):
        track = self.seguimiento.elegido()
        perfil_inicial = np.full((4, 3), 100.)
        for i in range(3):
            track['galeria'].append(dict(deteccion(0), frame=0, perfil_piernas=perfil_inicial + i))
        postura = dict(deteccion(1), perfil_piernas=np.full((4, 3), 150.))
        self.assertTrue(self.visibles(1, postura))
        self.assertFalse(self.seguimiento.rechazos_piernas)
        self.assertFalse(self.visibles(2))
        self.assertFalse(self.visibles(3, dict(postura, reid_frame=3)))

    def test_reaparicion_con_una_vista_reciente_del_mismo_jugador(self):
        track = self.seguimiento.elegido()
        track['galeria'].append(dict(deteccion(0, similitud=.75), frame=0))
        self.assertFalse(self.visibles(1))
        self.assertFalse(self.visibles(2, deteccion(2, similitud=.75)))
        self.assertFalse(self.visibles(3, deteccion(3, similitud=.75)))
        self.assertTrue(self.visibles(4, deteccion(4, similitud=.75)))

    def test_solape_breve_con_caja_inequivoca_conserva_id_y_congela_la_galeria(self):
        objetivo = self.seguimiento.elegido()
        originales = len(objetivo['galeria'])
        for frame in range(1, 8):
            lejos = dict(deteccion(frame, raw=9), box=np.array([55., 20., 100., 120.]))
            visible = self.visibles(frame, deteccion(frame, solape=.16), lejos)
            self.assertTrue(visible[0]['ocluido'])
            self.assertEqual(len(objetivo['galeria']), originales)
        self.assertFalse(self.visibles(8, deteccion(8, solape=.16)))

    def test_solape_breve_tolera_un_desplazamiento_moderado_de_camara(self):
        caja_proyectada = self.seguimiento.elegido()['historia'][-1]['box']
        caja_proyectada += np.array([-8.5, 0., -8.5, 0.])
        visible = self.visibles(1, deteccion(1, solape=.168))
        self.assertTrue(visible[0]['ocluido'])

    def test_dos_candidatos_parecidos_no_se_asocian_al_elegido(self):
        self.assertFalse(self.visibles(1))
        for frame in (2, 3, 4, 5):
            self.assertFalse(self.visibles(frame, deteccion(frame, similitud=.89),
                                           deteccion(frame, raw=9, similitud=.855)))
        self.assertIsNone(self.seguimiento.reaparicion.raw_autorizado)

    def test_bpbreid_recupera_un_raw_nuevo_con_ocultacion_parcial(self):
        self.assertFalse(self.visibles(1))
        for frame in (2, 3, 4):
            elegido = dict(deteccion(frame, raw=9, similitud=.60, solape=.15), similitud_bpbreid=.93)
            rival = dict(deteccion(frame, raw=10, similitud=.62), similitud_bpbreid=.79)
            visibles = self.visibles(frame, elegido, rival)
            if frame < 4:
                self.assertFalse(visibles)
        self.assertEqual(visibles[0]['raw_id'], 9)
        self.assertTrue(visibles[0]['ocluido'])
        self.assertEqual(self.seguimiento.recuperaciones, 1)

    def test_bpbreid_y_osnet_en_desacuerdo_dejan_la_identidad_pendiente(self):
        self.assertFalse(self.visibles(1))
        for frame in (2, 3, 4, 5):
            elegido = dict(deteccion(frame, raw=9, similitud=.60), similitud_bpbreid=.93)
            rival = dict(deteccion(frame, raw=10, similitud=.95), similitud_bpbreid=.79)
            self.assertFalse(self.visibles(frame, elegido, rival))
        self.assertIsNone(self.seguimiento.reaparicion.candidato)

    def test_bpbreid_admite_menor_margen_si_osnet_corrobora_al_mismo_jugador(self):
        self.assertFalse(self.visibles(1))
        for frame in (2, 3, 4):
            elegido = dict(deteccion(frame, raw=9, similitud=.94), similitud_bpbreid=.87)
            rival = dict(deteccion(frame, raw=10, similitud=.65), similitud_bpbreid=.81)
            visibles = self.visibles(frame, elegido, rival)
        self.assertEqual(visibles[0]['raw_id'], 9)
        self.assertEqual(self.seguimiento.reaparicion.raw_autorizado_partes, 9)

    def test_mascara_ambigua_conserva_continuidad_pero_no_autoriza_reaparicion(self):
        galeria = self.seguimiento.elegido()['galeria']
        for frame in range(1, 7):
            observacion = dict(deteccion(frame), apariencia_dudosa=True)
            self.assertTrue(self.visibles(frame, observacion))
        self.assertEqual([m['frame'] for m in galeria], [0])
        self.assertFalse(self.visibles(7))
        for frame in range(8, 12):
            observacion = dict(deteccion(frame, raw=9), apariencia_dudosa=True)
            self.assertFalse(self.visibles(frame, observacion))
        for frame in (12, 13):
            self.assertFalse(self.visibles(frame, deteccion(frame, raw=9)))
        self.assertTrue(self.visibles(14, deteccion(14, raw=9)))

    def test_no_cuenta_un_embedding_del_cuadro_anterior(self):
        self.assertFalse(self.visibles(1))
        for frame in (2, 3, 4, 5):
            self.assertFalse(self.visibles(frame, deteccion(frame, fresca=False)))
        self.assertIsNone(self.seguimiento.reaparicion.candidato)

    def test_un_dorsal_confirmado_reanuda_sin_la_racha_visual(self):
        self.seguimiento.elegido()['dorsal_fijo'] = '22'
        self.assertFalse(self.visibles(1))
        self.assertTrue(self.visibles(2, deteccion(2, raw=9, dorsal='22')))

    def test_recupera_la_identidad_despues_del_corte_con_tres_vistas_frescas(self):
        self.assertFalse(self.visibles(1))
        self.assertFalse(self.visibles(2, deteccion(2, fresca=False)))
        self.seguimiento.cambio_de_plano()
        for frame in (3, 4):
            self.assertFalse(self.visibles(frame, deteccion(frame)))
        self.assertTrue(self.visibles(5, deteccion(5)))

    def test_en_un_corte_se_reinicia_la_racha_de_comprobacion(self):
        self.assertFalse(self.visibles(1))
        self.assertFalse(self.visibles(2, deteccion(2)))
        self.assertFalse(self.visibles(3, deteccion(3)))
        self.seguimiento.cambio_de_plano()
        self.assertFalse(self.visibles(4, deteccion(4)))
        self.assertEqual(self.seguimiento.reaparicion.candidato.vistas, 1)

    def test_perdida_de_visibilidad_invalida_cache_y_consenso_del_raw(self):
        evidencia = EvidenciaVisual(SimpleNamespace(
            uniformes_azul_blanco=False, individual=True, equipo=False, sin_reid=True,
            cruces_largos=False, verificar_dorsales=False), 30., 'cpu', None)
        evidencia.vistos_limpios = {4}
        evidencia.cache_reid[4] = (0, np.ones(2))
        evidencia.dorsales.registrar(4, '22', 0)
        evidencia.obtener([], 1, self.seguimiento)
        self.assertNotIn(4, evidencia.cache_reid)
        self.assertNotIn(4, evidencia.dorsales.lecturas)

    def test_refinado_preserva_el_hueco_del_seguimiento_en_pausa(self):
        captura = MagicMock()
        captura.get.return_value = 30
        pistas = [{'frame': 1}, {'frame': 2}]
        metricas = [{'frame': 2, 'identidad_en_pausa': 'True'}]
        with (patch('video.refinado_individual.cv2.VideoCapture', return_value=captura),
              patch('video.refinado_individual.resolver_cruces', return_value={2: {}}) as resolver):
            resultado = refinar_exportacion('video.mp4', 'salida.mp4', [], metricas, 13, 0., 0, 3,
                                            pistas_locales=pistas, identidad_estricta=True)
        self.assertEqual(resolver.call_args.args[0], [pistas[0]])
        self.assertIsNone(resultado)


if __name__ == '__main__':
    unittest.main()
