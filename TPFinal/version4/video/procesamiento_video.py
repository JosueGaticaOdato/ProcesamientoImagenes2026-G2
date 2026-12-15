"""Orquesta las etapas de una corrida sin cargar modelos al importar el módulo."""

from functools import partial
from pathlib import Path
from time import perf_counter

import cv2
import torch

from cancha.estado_camara import EstadoCamara
from deteccion.cajas import CajasLocales, preparar_recortes
from deteccion.jugadores import DetectorJugadores, posible_jugador
from equipos.aprendizaje_video import aprender_uniformes_video
from identidad.evidencia import EvidenciaVisual
from identidad.seguimiento_jugadores import SeguimientoJugadores
from interfaz.avance_web import AvanceWeb
from interfaz.resultado_cuadro import ResultadoCuadro
from interfaz.sobreimpresion_reaparicion import dibujar_depuracion, registro_cuadro
from video.configuracion import CONFIANZA_TRACKING, MODELO_YOLO, TRACKER, YOLO_IMGSZ
from video.diagnostico import DiagnosticoCuadro
from video.exportacion import Exportacion
from video.exportacion_depuracion import ExportacionDepuracion
from video.lectura import abrir_tramo, posicionar


def procesar_video(opciones):
    """Prepara el tramo, aprende uniformes y ejecuta el tracking y la exportación."""
    if Path(opciones.video).resolve() == Path(opciones.salida).resolve():
        raise ValueError('La salida debe ser distinta del video original.')
    seleccion = opciones.individual or opciones.equipo
    duracion = opciones.segundos if opciones.segundos is not None else (0 if seleccion else 12)
    cv2.setNumThreads(1)
    dispositivo = 'cuda' if torch.cuda.is_available() else 'cpu'

    with abrir_tramo(opciones.video, opciones.inicio, duracion) as (captura, tramo):
        print(f'Dispositivo: {dispositivo}. Cargando YOLO11s…', flush=True)
        detector = DetectorJugadores(str(MODELO_YOLO))
        filtrar = partial(posible_jugador, uniformes_azul_blanco=opciones.uniformes_azul_blanco)
        uniformes = None
        if not opciones.uniformes_azul_blanco:
            uniformes = aprender_uniformes_video(
                captura, tramo, detector=detector, tamano=YOLO_IMGSZ,
                dispositivo=dispositivo, filtrar_jugador=filtrar)
            print('Uniformes aprendidos.' if uniformes.centros is not None
                  else 'Uniformes ambiguos. Se usará el resto de la evidencia.', flush=True)
        posicionar(captura, tramo.primero)
        evidencia = EvidenciaVisual(opciones, tramo.fps, dispositivo, uniformes)
        corrida = Corrida(opciones, tramo, detector, filtrar, uniformes, evidencia, dispositivo)
        corrida.ejecutar(captura)

    if opciones.individual:
        corrida.refinar()
    print(f'Video generado: {opciones.salida}', flush=True)


class Corrida:
    """Estado temporal que pertenece a un único tramo de video."""

    def __init__(self, opciones, tramo, detector, filtrar, uniformes, evidencia, dispositivo):
        self.opciones = opciones
        self.tramo = tramo
        self.detector = detector
        self.filtrar = filtrar
        self.uniformes = uniformes
        self.evidencia = evidencia
        self.dispositivo = dispositivo
        self.camara = EstadoCamara()
        self.seguimiento = SeguimientoJugadores(ventana=10, memoria=max(10, int(tramo.fps * 3)),
                                                  proteger_individual=opciones.individual,
                                                  diagnostico_reaparicion=opciones.depurar_reaparicion)
        self.resultado = ResultadoCuadro(opciones, tramo)
        self.exportacion = Exportacion(opciones.salida, tramo)
        self.depuracion = (ExportacionDepuracion(self.exportacion.carpeta, tramo)
                           if opciones.depurar_reaparicion else None)
        self.avance = AvanceWeb(tramo) if opciones.avance_web else None

    def ejecutar(self, captura):
        inicio = perf_counter()
        print(f'Procesando desde {self.tramo.segundo(0):.2f} s del video original…', flush=True)
        try:
            for indice, frame in self.tramo.cuadros(captura):
                self.procesar_cuadro(indice, frame)
                if (indice + 1) % 100 == 0:
                    velocidad = (indice + 1) / max(perf_counter() - inicio, .001)
                    print(f'Frames procesados: {indice + 1} / {self.tramo.total_objetivo} | '
                          f'{velocidad:.2f} frames/s', flush=True)
            self.exportacion.finalizar(self.uniformes, self.resultado)
        finally:
            self.exportacion.cerrar()
            if self.depuracion is not None:
                self.depuracion.cerrar()

    def procesar_cuadro(self, indice, frame):
        diagnostico = DiagnosticoCuadro()
        estimacion = self.camara.estimar(frame)
        diagnostico.etapa('camara')
        resultados = self.detector.seguir(frame, confianza=CONFIANZA_TRACKING, tamano=YOLO_IMGSZ,
                                          tracker=str(TRACKER), dispositivo=self.dispositivo)
        cajas = CajasLocales.desde_resultado(resultados[0])
        diagnostico.etapa('detector')
        plano = self.camara.resolver(frame, cajas.coordenadas, estimacion)
        if plano.cambio or plano.corte:
            self.seguimiento.cambio_de_plano()
            if self.opciones.individual:
                self.evidencia.reiniciar_tras_corte()
        if not plano.cercano:
            self.seguimiento.compensar_camara(plano.matriz)

        descartes = {} if self.depuracion is not None else None
        recortes, pendientes, duplicados = preparar_recortes(
            frame, cajas, plano, indice, self.seguimiento, self.filtrar,
            self.uniformes, self.opciones.uniformes_azul_blanco, descartes=descartes)
        detecciones, intentos = self.evidencia.obtener(recortes, indice, self.seguimiento)
        diagnostico.etapa('apariencia_ocr')

        esperando = self.resultado.vista is not None and self.exportacion.primero is None
        visibles = self.seguimiento.actualizar(detecciones, indice, permitir_seleccion=esperando)
        predicciones = ([] if plano.cercano else
                        self.seguimiento.predecir(indice, self.tramo.ancho, self.tramo.alto, visibles))
        diagnostico.etapa('asociacion')
        self.resultado.seleccionar(frame, cajas.coordenadas, plano, visibles, self.seguimiento)
        self.exportacion.registrar_pistas(indice, detecciones, self.seguimiento.rechazos_piernas)

        self.exportacion.diagnostico.append(diagnostico.fila(
            indice, self.tramo.segundo(indice), plano, self.seguimiento, cajas,
            detecciones, visibles, predicciones, duplicados, intentos,
            identidad_en_pausa=self.resultado.identidad_en_pausa))
        self.exportacion.registrar_trayectorias(indice, self.resultado.filtrar_grupo(visibles), detecciones)
        confirmados = {j['raw_id'] for j in visibles}
        pendientes.extend((d['box'], d['confianza']) for d in detecciones if d['raw_id'] not in confirmados)
        imagen, estado = self.resultado.renderizar(frame, indice, plano, visibles, predicciones, pendientes)

        if self.resultado.vista is None or self.resultado.id_seleccionado is not None:
            self.exportacion.abrir(indice)
            self.exportacion.escribir(imagen, indice)
            previa = imagen
            if self.depuracion is not None:
                registro = registro_cuadro(self.seguimiento, self.resultado, self.tramo, indice,
                                            plano, cajas, descartes, self.evidencia.osnet is not None)
                previa = dibujar_depuracion(frame, registro)
                self.depuracion.escribir(previa, registro)
            if self.avance is not None:
                self.avance.publicar(previa, indice, estado)

    def refinar(self):
        from video.refinado_individual import refinar_exportacion

        print('Revisando reapariciones del jugador seleccionado...', flush=True)
        datos = self.exportacion
        try:
            refinado = refinar_exportacion(
                self.opciones.video, self.opciones.salida, datos.trayectorias, datos.diagnostico,
                self.resultado.id_seleccionado, self.opciones.inicio, datos.primero, len(datos.diagnostico),
                lector=self.evidencia.lector, referencias=self.resultado.referencias,
                excluir_inferior=self.resultado.excluir, camara_fija=self.opciones.camara_fija,
                dispositivo_reid=self.dispositivo, pistas_locales=datos.pistas, uniformes=self.uniformes,
                reid_cruces=self.evidencia.osnet is not None, cruces_largos=self.opciones.cruces_largos,
                nombre_jugador=self.resultado.nombre, identidad_estricta=True)
            if refinado is not None:
                _, extras, _ = refinado
                print(f'Se recuperaron {extras} cuadros adicionales.', flush=True)
        except (ImportError, RuntimeError, OSError, cv2.error) as error:
            print(f'No se pudo completar el refinado: {error}', flush=True)
