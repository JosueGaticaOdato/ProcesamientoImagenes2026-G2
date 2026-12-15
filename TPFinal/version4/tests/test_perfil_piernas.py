"""Regresiones de identidad en cruces con indumentaria similar."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from deteccion.perfil_piernas import color_zapatillas, distancia_perfiles, perfil_piernas
from identidad.seguimiento_jugadores import SeguimientoJugadores
from video.refinado_individual import refinar_exportacion


CAJA = np.array([20., 0., 90., 195.])


def escena(inicio_media, ajuste_brillo=0, tono=(108, 146, 178), calzado=None):
    """Dos piernas sobre un piso uniforme, con medias de largo variable."""
    imagen = np.full((210, 110, 3), (49, 86, 132), dtype=np.uint8)
    for x in (32, 58):
        imagen[109:176, x:x + 15] = tono
        imagen[inicio_media:176, x:x + 15] = (235, 235, 235)
        if calzado is not None:
            imagen[177:193, x:x + 16] = calzado
    return np.clip(imagen.astype(np.int16) + ajuste_brillo, 0, 255).astype(np.uint8)


class PerfilPiernasTest(unittest.TestCase):
    def setUp(self):
        self.larga = perfil_piernas(escena(120), CAJA)
        self.corta = perfil_piernas(escena(163), CAJA)
        self.larga_sombra = perfil_piernas(escena(120, ajuste_brillo=-12), CAJA)

    def deteccion(self, perfil, dorsal=None):
        return dict(box=CAJA.copy(), raw_id=4, equipo=0, equipo_fuerte=True,
                    vector=np.ones(1), histograma=np.ones(1), reid=np.ones(1), partes={},
                    perfil_piernas=perfil, ocluido=False, dorsal=dorsal, dorsal_verificado=dorsal is not None)

    def test_color_por_franjas_distingue_media_corta_bajo_cambio_de_luz(self):
        corta = distancia_perfiles(self.larga, self.corta)
        larga = distancia_perfiles(self.larga, self.larga_sombra)
        self.assertGreater(corta, 23)
        self.assertLess(larga, 14)

    def test_conserva_el_color_visible_de_las_piernas_con_medias_iguales(self):
        contraste = perfil_piernas(escena(163, tono=(38, 48, 65)), CAJA)
        self.assertGreater(distancia_perfiles(self.corta, contraste), 23)

    def test_calzado_distingue_colores_sin_cambiar_la_senal_de_medias(self):
        blanca = escena(120, calzado=(230, 230, 230))
        roja = escena(120, calzado=(30, 35, 225))
        np.testing.assert_array_equal(perfil_piernas(blanca, CAJA), perfil_piernas(roja, CAJA))
        color_blanco = color_zapatillas(blanca, CAJA)
        color_rojo = color_zapatillas(roja, CAJA)
        self.assertIsNotNone(color_blanco)
        self.assertIsNotNone(color_rojo)
        self.assertIsNone(color_zapatillas(escena(120), CAJA))

        seguimiento = SeguimientoJugadores()
        seguimiento.id_prioritario = 13
        referencia = dict(self.deteccion(self.larga), color_zapatillas=color_blanco,
                          partes={'cuerpo': np.ones(1), 'shorts': np.ones(1)})
        galeria = [dict(referencia, frame=i) for i in (0, 5, 10)]
        elegido = dict(id=13, equipo=0, historia=galeria, galeria=galeria)
        otra = dict(referencia, color_zapatillas=color_rojo)
        mismo_color = seguimiento.costo(elegido, referencia, 11)
        otro_color = seguimiento.costo(elegido, otra, 11)
        self.assertGreater(otro_color, mismo_color + .05)
        self.assertLess(otro_color, .60)
        retorno_blanco = dict(historia=[dict(referencia, frame=20)])
        retorno_rojo = dict(historia=[dict(otra, frame=20)])
        self.assertGreater(seguimiento.costo_reidentificacion(elegido, retorno_rojo, 0),
                           seguimiento.costo_reidentificacion(elegido, retorno_blanco, 0) + .05)
        self.assertFalse(seguimiento.rechazos_piernas)
        self.assertEqual(seguimiento.penalizar_calzado(elegido, dict(otra, ocluido=True)), 0.)
        self.assertEqual(seguimiento.penalizar_calzado(dict(elegido, galeria=galeria[:1]), otra), 0.)

    def test_piso_sin_primer_plano_y_caja_recortada_quedan_sin_evidencia(self):
        piso = np.full((210, 110, 3), (49, 86, 132), dtype=np.uint8)
        self.assertIsNone(perfil_piernas(piso, CAJA))
        self.assertIsNone(perfil_piernas(escena(120)[:195], CAJA))

    def test_mismo_id_local_no_reemplaza_al_elegido_con_medias_distintas(self):
        seguimiento = SeguimientoJugadores()
        seguimiento.id_prioritario = 13
        galeria = [dict(self.deteccion(self.larga), frame=i) for i in (0, 5, 10)]
        elegido = dict(id=13, equipo=0, dorsal_fijo='22', historia=galeria, galeria=galeria)
        seguimiento.tracks = [elegido]
        seguimiento.propietarios_raw[4] = 13

        candidata = self.deteccion(self.corta)
        self.assertGreaterEqual(seguimiento.costo(elegido, candidata, 11), 1000)
        self.assertIn(4, seguimiento.rechazos_piernas)
        self.assertFalse(seguimiento.memoria_confiable(elegido, candidata))
        self.assertLess(seguimiento.costo(elegido, self.deteccion(self.larga_sombra), 11), .60)
        self.assertLess(seguimiento.costo(elegido, self.deteccion(None), 11), .60)
        self.assertLess(seguimiento.costo(elegido, self.deteccion(self.corta, dorsal='22'), 11), .10)

    def test_refinado_conserva_el_rechazo_de_la_primera_pasada(self):
        captura = MagicMock()
        captura.get.return_value = 30
        pistas = [{'frame': 1}, {'frame': 2, 'contradice_perfil_piernas': 'True'}]
        with (patch('video.refinado_individual.cv2.VideoCapture', return_value=captura),
              patch('video.refinado_individual.resolver_cruces', return_value={}) as resolver):
            refinar_exportacion('video.mp4', 'salida.mp4', [], [], 13, 0., 0, 3,
                                pistas_locales=pistas, identidad_estricta=True)
        self.assertEqual(resolver.call_args.args[0], [pistas[0]])

    def test_una_vista_aislada_no_basta_para_bloquear(self):
        seguimiento = SeguimientoJugadores()
        seguimiento.id_prioritario = 13
        referencia = dict(self.deteccion(self.larga), frame=0)
        elegido = dict(id=13, equipo=0, historia=[referencia], galeria=[referencia])
        self.assertLess(seguimiento.costo(elegido, self.deteccion(self.corta), 1), .60)


if __name__ == '__main__':
    unittest.main()
