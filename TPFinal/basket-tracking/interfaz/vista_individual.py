"""Gestiona la seleccion y presentacion cuadro a cuadro del jugador elegido junto con su recorrido. Usa OpenCV y NumPy y conecta la proyeccion de cancha con la vista."""
import cv2
import numpy as np

from analitica.trayectoria import RecorridoCancha
from cancha.homografia import ProyeccionCancha
from cancha.minimapa import CalibracionMapa
from cancha.referencias import recuperar_calibracion
from interfaz.presentacion_individual import resaltar_jugador
from interfaz.ventanas_individual import crear_ventanas


class VistaIndividual:
    ventana = 'Tracking individual'

    def __init__(self, fps, camara_fija=False, excluir_inferior=0.,
                 referencias=(), inicio=0., video=None, procesar_sin_vista=False, seleccion=None,
                 mapa_auxiliar=True):
        self.id = None
        self.pista = None
        self.fps = fps
        self.camara_fija = camara_fija
        self.pausa = False
        self.eligiendo = True
        self.primera_seleccion = True
        self.procesar_sin_vista = procesar_sin_vista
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
        perfil = self.anclajes[0].get('minimapa') if self.anclajes else None
        self.mapa = CalibracionMapa(perfil) if perfil and mapa_auxiliar and not camara_fija else None
        self.referencias = iter(self.anclajes)
        self.referencia = next(self.referencias, None)
        self.proximo_intento_calibracion = 0
        self.plano_cercano = False
        self.botones = {}
        self.ventanas = None if procesar_sin_vista else crear_ventanas(self.ventana, None, self.click)

    def click(self, evento, x, y, flags, datos):
        if evento != cv2.EVENT_LBUTTONDOWN:
            return
        for accion, (x1, y1, x2, y2) in self.botones.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                if accion == 'play':
                    self.pausa = not self.pausa
                elif accion == 'elegir':
                    self.eligiendo = self.pausa = True
                else:
                    self.salir = True
                return
        if not self.eligiendo or x >= self.ancho_vista or y >= self.alto_vista:
            return
        x, y = x / self.escala_x, y / self.escala_y
        self.seleccionar_en(x, y)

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
            self.eligiendo = self.pausa = False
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

    def preparar_plano(self, frame, cajas, cercano):
        """Actualiza una sola vez el plano que usan la asociación y el mapa."""
        self.contador += 1
        self.plano_cercano = cercano
        self.frame, self.cajas = frame, cajas
        if cercano:
            self.proyeccion.invalidar()
            self.recorrido.cortar()
        self.anclar_cancha(cercano)
        self.calibracion_actual = None
        self.calibrar_al_seleccionar = self.id is None
        if self.id is not None and not cercano:
            self.calibracion_actual = self.calibrar_plano()

    def calibrar_plano(self):
        if self.calibracion_manual or self.camara_fija:
            return self.proyeccion.calibracion_manual()
        return self.proyeccion.actualizar(self.frame, self.cajas)

    def presentar(self, frame, cajas, visibles, cercano, pendientes=(), confirmar=None, *, preparado=False):
        if not preparado:
            self.preparar_plano(frame, cajas, cercano)
        self.visibles = visibles = [
            j for j in visibles if j['confianza'] >= (.15 if j['jugador_id'] == self.pista else .25)]
        self.confirmar = confirmar
        self.confirmado_manual = None
        self.seleccionables = ([j for j in visibles if not j.get('ocluido') and j['confianza'] >= .25]
                               + [j for j in pendientes if j['confianza'] >= .25])
        if self.procesar_sin_vista:
            if self.seleccion is not None and self.id is None:
                alto, ancho = frame.shape[:2]
                self.seleccionar_en(self.seleccion[0] * ancho, self.seleccion[1] * alto)
                if self.id is None:
                    raise RuntimeError(self.mensaje or 'No hay un jugador seleccionable en ese punto.')
            if self.id is not None or not any(j['equipo'] != 2 for j in self.seleccionables):
                return True
            if self.ventanas is None:
                self.ventanas = crear_ventanas(self.ventana, None, self.click)
            self.pausa = True
        if self.primera_seleccion and any(j['equipo'] != 2 for j in self.seleccionables):
            self.pausa = True
            self.primera_seleccion = False
        alto, ancho = frame.shape[:2]
        self.ancho_vista = min(820, ancho)
        self.alto_vista = max(1, round(alto * self.ancho_vista / ancho))
        self.escala_x, self.escala_y = self.ancho_vista / ancho, self.alto_vista / alto
        self.salir = False
        while True:
            self.ventanas.mostrar(self.ventana, self.componer())
            tecla = self.ventanas.esperar(25 if self.pausa else max(1, round(1000 / self.fps)))
            if tecla == ord('q') or self.salir:
                return False
            if self.procesar_sin_vista and self.id is not None:
                self.cerrar()
                return True
            if tecla == ord(' '):
                self.pausa = not self.pausa
            elif tecla == ord('r'):
                self.eligiendo = self.pausa = True
            if not self.pausa:
                return True

    def componer(self):
        frame = cv2.resize(self.frame, (self.ancho_vista, self.alto_vista))
        if self.eligiendo:
            for j in self.seleccionables:
                if j['equipo'] == 2:
                    continue
                x1, y1, x2, y2 = j['box']
                color = (110, 205, 240) if 'clave_pendiente' in j else (70, 225, 125)
                cv2.rectangle(frame, (round(x1*self.escala_x), round(y1*self.escala_y)),
                              (round(x2*self.escala_x), round(y2*self.escala_y)), color, 2)
        else:
            jugador = self.seleccionado()
            if jugador is not None:
                escalas = [self.escala_x, self.escala_y] * 2
                jugador = dict(jugador, box=[p * e for p, e in zip(jugador['box'], escalas)])
            frame = resaltar_jugador(frame, jugador)

        ancho_mapa = 350
        alto_mapa = round(ancho_mapa * self.recorrido.lienzo.shape[0] / self.recorrido.lienzo.shape[1])
        contenido = max(self.alto_vista, alto_mapa + 95)
        lienzo = np.full((contenido + 54, self.ancho_vista + ancho_mapa + 24, 3), (33, 30, 27), np.uint8)
        lienzo[:self.alto_vista, :self.ancho_vista] = frame
        lateral = self.ancho_vista + 12
        self.texto(lienzo, 'Recorrido en cancha', lateral, 24, .65)
        lienzo[38:38+alto_mapa, lateral:lateral+ancho_mapa] = cv2.resize(
            self.recorrido.imagen(), (ancho_mapa, alto_mapa), interpolation=cv2.INTER_AREA)
        estado = ('Clic en un jugador para seleccionarlo' if self.eligiendo else
                  f'Jugador {self.id}  |  ' + ('Visible' if self.seleccionado() else 'Buscando reaparicion'))
        self.texto(lienzo, estado, lateral, alto_mapa + 62)
        self.texto(lienzo, self.mensaje, lateral, alto_mapa + 84, .44)
        self.botones = {}
        if self.procesar_sin_vista:
            botones = [('play', 'Siguiente cuadro', 12, 155), ('salir', 'Cancelar', 178, 100)]
        else:
            botones = [
                ('play', 'Reproducir' if self.pausa else 'Pausar', 12, 115),
                ('elegir', 'Elegir jugador', 138, 124),
                ('salir', 'Guardar y salir', 274, 135),
            ]
        for accion, texto, x, ancho in botones:
            y = contenido + 9
            self.botones[accion] = (x, y, x + ancho, y + 34)
            cv2.rectangle(lienzo, (x, y), (x + ancho, y + 34), (75, 68, 59), -1)
            self.texto(lienzo, texto, x + 10, y + 22)
        segundo = self.inicio + self.contador / self.fps
        self.texto(lienzo, f'{int(segundo//60):02}:{segundo%60:04.1f}', lienzo.shape[1] - 85, contenido + 31)
        return lienzo

    @staticmethod
    def texto(imagen, texto, x, y, escala=.51):
        cv2.putText(imagen, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala,
                    (247, 245, 240), 1, cv2.LINE_AA)

    def seleccionado(self):
        jugador = next((j for j in self.visibles if j['jugador_id'] == self.pista), None)
        return dict(jugador, jugador_id=self.id) if jugador is not None else None

    def jugador_para_video(self):
        return self.seleccionado() or self.recuadro_temporal

    def registrar(self, indice, cambio_de_plano=False, *, mostrar_ultima_posicion=True):
        jugador = self.seleccionado()
        self.recuadro_temporal = None
        if cambio_de_plano:
            self.ultima_observacion = None
            self.recorrido.cortar()
            if self.mapa:
                self.mapa.ultimo_corte = self.inicio + indice / self.fps
        if jugador is not None:
            if not jugador.get('ocluido'):
                self.ultima_observacion = (indice, jugador)
        elif mostrar_ultima_posicion and self.ultima_observacion is not None:
            previo, ultimo = self.ultima_observacion
            if ultimo['jugador_id'] == self.id and 0 < indice - previo <= .35 * self.fps:
                self.recuadro_temporal = dict(ultimo, posicion_anterior=True)
        punto = None
        calibracion = self.calibracion_actual
        if self.id is not None:
            if self.calibrar_al_seleccionar and not self.plano_cercano:
                calibracion = self.calibrar_plano()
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
        # Mantener una misma perspectiva visual durante todo el paneo.
        # La asociación y las estadísticas siguen recibiendo el punto original.
        visual = None
        segundo = self.inicio + indice / self.fps
        paneo = self.mapa is not None and self.mapa.en_paneo(segundo)
        if (self.mapa and not self.plano_cercano and jugador is not None
                and not jugador.get('ocluido') and (punto is None or paneo)):
            previo = self.recorrido.frame_visual
            dt = (indice - previo) / self.fps if previo is not None else 0.
            visual = self.mapa.proyectar(segundo, jugador['box'], self.frame.shape,
                                         calibracion, self.recorrido.posicion_visual, dt)
        # Si un paso del paneo falla el control de velocidad, esperar al siguiente
        # en lugar de alternar entre dos homografías con distinto error de ajuste.
        self.recorrido.observar(indice, punto, dibujar=not paneo and visual is None)
        if visual is not None:
            self.recorrido.dibujar_posicion(indice, visual)
        return punto

    def cerrar(self):
        if self.ventanas is not None:
            self.ventanas.cerrar()
            self.ventanas = None
