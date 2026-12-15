"""Prediccion de cajas y compensacion de camara en el espacio de imagen."""
import numpy as np
from cancha.movimiento import trasladar_caja


class MovimientoPistas:
    """Reglas internas de SeguimientoJugadores."""

    def conocido(self, raw_id, box, frame):
        for track in self.tracks:
            if track['id'] is None or not track.get('espacio_valido', True):
                continue
            ultimo = track['historia'][-1]
            dt = frame - ultimo['frame']
            if dt > 15:
                continue
            alto = max(1., ultimo['box'][3] - ultimo['box'][1])
            proporcion = (box[3] - box[1]) / alto
            distancia = np.linalg.norm(self.centro(box) - self.centro(ultimo['box'])) / alto
            raw_familiar = self.raw_coincide(track, raw_id, frame)
            geometria_cercana = (dt <= 3 and distancia <= .6
                                and self.iou(ultimo['box'], box) >= .35)
            if (raw_familiar or geometria_cercana) and .5 <= proporcion <= 2.0 and distancia <= 2.0:
                return True
        return False

    def cambio_de_plano(self):
        if self.reaparicion is not None:
            self.reaparicion.reiniciar()
        self.tracks = [t for t in self.tracks if t['id'] is not None]
        self.propietarios_raw.clear()
        self.pendientes.clear()
        for track in self.tracks:
            track['espacio_valido'] = False
            track['aliases'] = {}

    def predecir(self, frame, ancho, alto, visibles, max_frames=5):
        ids_visibles = {d['jugador_id'] for d in visibles}
        predicciones = []
        for track in self.tracks:
            if track['id'] is None or track['id'] in ids_visibles or not track.get('espacio_valido', True):
                continue
            historia = list(track['historia'])
            ultimo = historia[-1]
            gap = frame - ultimo['frame']
            if not 1 <= gap <= max_frames:
                continue
            velocidad = np.zeros(2)
            if len(historia) >= 2:
                primero = historia[max(0, len(historia) - 3)]
                velocidad = (self.centro(ultimo['box']) - self.centro(primero['box'])) / max(
                    1, ultimo['frame'] - primero['frame'])
            box = ultimo['box'].copy() + np.tile(velocidad * gap, 2)
            box[[0, 2]] = np.clip(box[[0, 2]], 0, ancho - 1)
            box[[1, 3]] = np.clip(box[[1, 3]], 0, alto - 1)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            if any(self.iou(box, d['box']) > .5 for d in visibles):
                continue
            predicciones.append(dict(ultimo, box=box, jugador_id=track['id'],
                                     equipo=track['equipo'], dorsal=self.dorsal_confirmado(track),
                                     frames_predichos=gap))
        return predicciones

    def compensar_camara(self, matriz):
        if matriz is None:
            return
        vistos = set()
        for track in self.tracks:
            for muestra in track['historia']:
                if id(muestra) in vistos:
                    continue
                vistos.add(id(muestra))
                muestra['box'] = trasladar_caja(muestra['box'], matriz)
