"""Gestiona la seleccion y presentacion cuadro a cuadro del jugador elegido junto con su recorrido. Usa OpenCV y NumPy y conecta la proyeccion de cancha con la vista."""
import cv2
import numpy as np

from analitica.trayectoria import RecorridoCancha
from cancha.homografia import ProyeccionCancha
from cancha.referencias import recuperar_calibracion


class VistaIndividual:
    def __init__(self, fps, camara_fija=False, excluir_inferior=0.,
                 referencias=(), inicio=0., video=None, seleccion=None):
        self.id = None
        self.pista = None
        self.fps = fps
        self.camara_fija = camara_fija
        self.seleccion = seleccion
        self.proyeccion = ProyeccionCancha(excluir_inferior=excluir_inferior)
        self.recorrido = RecorridoCancha(fps)
        self.mensaje = ''
        self.contador = -1
        self.ultima_observacion = None
        self.recuadro_temporal = None
        self.inicio = inicio
        self.video = video
        self.anclajes = tuple(referencias)
        self.referencias = iter(self.anclajes)
        self.referencia = next(self.referencias, None)
        self.proximo_intento_calibracion = 0
        self.plano_cercano = False

    def seleccionar_en(self, x, y):
        candidatos = [j for j in self.seleccionables if j['equipo'] != 2
                      and j['box'][0] <= x <= j['box'][2] and j['box'][1] <= y <= j['box'][3]]
        if len(candidatos) == 1:
            candidato = candidatos[0]
            if 'clave_pendiente' in candidato:
                jugador = self.confirmar(candidato['clave_pendiente'])
                if jugador is None:
                    self.mensaje = 'Identidad en uso. Espera la asociacion automatica.'
                    return
                self.visibles.append(jugador)
                self.confirmado_manual = jugador
                candidato = jugador
            nuevo = candidato['jugador_id']
            if nuevo != self.id:
                self.id = nuevo
                self.recorrido.limpiar()
            self.pista = nuevo
            self.mensaje = ''
        elif candidatos:
            self.mensaje = 'Recuadros superpuestos. Elegi otro cuadro.'

    def anclar_cancha(self, cercano):
        self.calibracion_manual = False
        segundo = self.inicio + self.contador / self.fps
        vigente = None
        while self.referencia is not None and self.referencia['segundo'] <= segundo + .5 / self.fps:
            vigente = self.referencia
            self.referencia = next(self.referencias, None)
        if cercano or vigente is None:
            return
        imagen, cajas = self.frame, self.cajas
        if segundo - vigente['segundo'] > .5 / self.fps:
            captura = cv2.VideoCapture(self.video)
            try:
                captura.set(cv2.CAP_PROP_POS_MSEC, vigente['segundo'] * 1000)
                ok, imagen = captura.read()
            finally:
                captura.release()
            if not ok:
                return
            cajas = []
        alto, ancho = imagen.shape[:2]
        puntos = np.float32(vigente['puntos']) * [ancho, alto]
        if self.proyeccion.calibrar(imagen, puntos, cajas, vigente['sector']):
            self.calibracion_manual = imagen is self.frame
            self.recorrido.cortar()

    def presentar(self, frame, cajas, visibles, cercano, pendientes=(), confirmar=None):
        self.contador += 1
        self.plano_cercano = cercano
        self.frame, self.cajas = frame, cajas
        self.visibles = visibles = [
            j for j in visibles if j['confianza'] >= (.20 if j['jugador_id'] == self.pista else .25)]
        self.confirmar = confirmar
        self.confirmado_manual = None
        self.seleccionables = ([j for j in visibles if not j.get('ocluido') and j['confianza'] >= .25]
                               + [j for j in pendientes if j['confianza'] >= .25])
        if cercano:
            self.proyeccion.invalidar()
            self.recorrido.cortar()
        self.anclar_cancha(cercano)
        if self.seleccion is not None and self.id is None:
            alto, ancho = frame.shape[:2]
            self.seleccionar_en(self.seleccion[0] * ancho, self.seleccion[1] * alto)
            if self.id is None:
                raise RuntimeError(self.mensaje or 'No hay un jugador seleccionable en ese punto.')

    def seleccionado(self):
        jugador = next((j for j in self.visibles if j['jugador_id'] == self.pista), None)
        return dict(jugador, jugador_id=self.id) if jugador is not None else None

    def jugador_para_video(self):
        return self.seleccionado() or self.recuadro_temporal

    def registrar(self, indice, cambio_de_plano=False):
        jugador = self.seleccionado()
        self.recuadro_temporal = None
        if cambio_de_plano:
            self.ultima_observacion = None
            self.recorrido.cortar()
        if jugador is not None:
            if not jugador.get('ocluido'):
                self.ultima_observacion = (indice, jugador)
        elif self.ultima_observacion is not None:
            previo, ultimo = self.ultima_observacion
            if ultimo['jugador_id'] == self.id and 0 < indice - previo <= .35 * self.fps:
                self.recuadro_temporal = dict(ultimo, posicion_anterior=True)
        punto = None
        calibracion = None
        if self.id is not None:
            calibracion = (self.proyeccion.calibracion_manual()
                           if self.calibracion_manual or self.camara_fija else
                           self.proyeccion.actualizar(self.frame, self.cajas))
            if (calibracion is None and jugador is not None and not jugador.get('ocluido')
                    and not self.camara_fija and not self.plano_cercano
                    and self.video and self.anclajes and indice >= self.proximo_intento_calibracion):
                self.proximo_intento_calibracion = indice + max(1, round(self.fps))
                resultado = recuperar_calibracion(
                    self.video, self.fps, self.inicio + indice / self.fps, self.frame, self.cajas,
                    self.anclajes, self.proyeccion.excluir_inferior)
                if resultado is not None:
                    self.proyeccion, calibracion = resultado
        if jugador is not None and not jugador.get('ocluido'):
            punto, self.mensaje = self.proyeccion.diagnosticar(jugador['box'], self.frame.shape,
                                                               calibracion)
        elif jugador is not None:
            self.mensaje = 'Solape parcial. Recorrido en pausa.'
        self.recorrido.observar(indice, punto)
