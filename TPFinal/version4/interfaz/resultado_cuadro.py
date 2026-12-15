"""Selecciona el objetivo, aplica el filtro de modo y dibuja el cuadro final."""

import cv2
import numpy as np

from cancha.referencias import cargar_referencias
from interfaz.presentacion_equipos import dibujar_jugador
from interfaz.presentacion_individual import agregar_mapa, resaltar_jugador
from interfaz.vista_individual import VistaIndividual


class ResultadoCuadro:
    def __init__(self, opciones, tramo):
        self.individual = opciones.individual
        self.por_equipo = opciones.equipo
        self.nombre = ' '.join(opciones.nombre_jugador.split())[:40]
        self.vista = None
        self.id_seleccionado = None
        self.identidad_en_pausa = False
        self.equipo = None
        self.referencias = cargar_referencias(opciones.video, opciones.calibracion) if self.individual else ()
        franja = opciones.excluir_franja_inferior
        self.excluir = (franja / 100 if franja is not None else
                        .15 if self.referencias and opciones.calibracion is None else 0.)
        if self.individual or self.por_equipo:
            self.vista = VistaIndividual(
                tramo.fps, camara_fija=opciones.camara_fija, excluir_inferior=self.excluir,
                referencias=self.referencias, inicio=tramo.segundo(0), video=opciones.video,
                seleccion=opciones.seleccion)

    def seleccionar(self, frame, cajas, plano, visibles, seguimiento):
        if self.vista is None:
            return
        if plano.cambio or plano.corte:
            self.vista.proyeccion.invalidar()
        self.vista.presentar(frame, cajas, visibles, plano.cercano,
                                         seguimiento.seleccionables_pendientes(), seguimiento.confirmar_pendiente)
        self.id_seleccionado = self.vista.pista
        if self.individual:
            seguimiento.id_prioritario = self.id_seleccionado
            self.identidad_en_pausa = self.id_seleccionado is not None and self.vista.seleccionado() is None
            if self.identidad_en_pausa:
                self.vista.ultima_observacion = None
        # VistaIndividual filtra su propia lista; el registro general también incluye la selección manual.
        manual = self.vista.confirmado_manual
        if manual is not None:
            visibles.append(manual)
        if self.por_equipo and self.equipo is None and self.id_seleccionado is not None:
            pista = next((t for t in seguimiento.tracks if t['id'] == self.id_seleccionado), None)
            if pista is not None and pista['equipo'] in (0, 1):
                self.equipo = pista['equipo']
                print(f"Equipo {('A' if self.equipo == 0 else 'B')} seleccionado.")

    def filtrar_grupo(self, jugadores):
        if not self.por_equipo:
            return jugadores
        return [j for j in jugadores if self.equipo is not None and j['equipo'] == self.equipo]

    def renderizar(self, frame, indice, plano, visibles, predicciones, pendientes):
        """Devuelve el cuadro anotado y el estado breve para la vista web."""
        if self.individual:
            self.vista.registrar(indice, cambio_de_plano=plano.cambio or plano.corte)
            jugador = self.vista.jugador_para_video()
            imagen = resaltar_jugador(frame, jugador, self.nombre)
            if self.vista.id is not None:
                agregar_mapa(imagen, self.vista.recorrido.lienzo)
            estado = 'Buscando al jugador' if self.identidad_en_pausa else estado_individual(jugador)
            return imagen, estado

        imagen = frame.copy()
        if not self.por_equipo:
            if plano.cancha is not None:
                cv2.polylines(imagen, [np.round(plano.cancha).astype(np.int32)], True,
                              (0, 255, 0), 3, cv2.LINE_AA)
            for caja, confianza in pendientes:
                dibujar_jugador(imagen, caja, None, None, confianza,
                             estado='Primer plano' if plano.cercano else None)
        for jugador in self.filtrar_grupo(predicciones):
            dibujar_jugador(imagen, jugador['box'], jugador['jugador_id'], jugador['equipo'],
                         0., dorsal=jugador['dorsal'],
                         estado=f"Predicho {jugador['frames_predichos']}f")
        for jugador in self.filtrar_grupo(visibles):
            dibujar_jugador(imagen, jugador['box'], jugador['jugador_id'], jugador['equipo'],
                         jugador['confianza'],
                         dorsal=jugador['dorsal'])
        if not self.por_equipo:
            return imagen, 'Todos los jugadores'
        return imagen, ('Equipo sin confirmar' if self.equipo is None else
                        f"Equipo {'A' if self.equipo == 0 else 'B'}")


def estado_individual(jugador):
    if jugador is None:
        return 'Sin identificar'
    if jugador.get('posicion_anterior'):
        return 'Última posición'
    return 'Solape parcial' if jugador.get('ocluido') else 'Jugador visible'
