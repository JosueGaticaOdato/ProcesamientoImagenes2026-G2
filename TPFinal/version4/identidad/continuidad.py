"""Continuidad de pistas locales y proteccion de la identidad seleccionada."""
import numpy as np


class ContinuidadPistas:
    """Reglas internas de SeguimientoJugadores."""

    def raw_coincide(self, track, raw_id, frame):
        if raw_id < 0:
            return False
        propietario = self.propietarios_raw.get(raw_id)
        if track['id'] is not None and propietario is not None and propietario != track['id']:
            return False
        ultimo = track['historia'][-1]
        return (ultimo['raw_id'] == raw_id or
                frame - track.get('aliases', {}).get(raw_id, -1000000) <= self.memoria)

    def salto_a_pista_ajena(self, track, deteccion, frame):
        if self.id_prioritario is None or track['id'] != self.id_prioritario or not track.get('espacio_valido', True):
            return False
        propietario = self.propietarios_raw.get(deteccion['raw_id'])
        if propietario is None or propietario == track['id']:
            return False
        ultimo = track['historia'][-1]
        if not 0 < frame - ultimo['frame'] <= min(10, self.ventana):
            return False
        alto = max(1., ultimo['box'][3] - ultimo['box'][1])
        distancia = np.linalg.norm(self.centro(deteccion['box']) - self.centro(ultimo['box']))
        return distancia > 2.5 * alto

    def continuidad_limpia_del_elegido(self, track, deteccion, frame):
        """Reconoce la misma caja en cuadros adyacentes cuando sigue bien delimitada."""
        if not self.verificar_elegido or self.id_prioritario is None or track['id'] != self.id_prioritario:
            return False
        ultimo = track['historia'][-1]
        return (track.get('espacio_valido', True) and frame == ultimo['frame'] + 1
                and deteccion['raw_id'] >= 0 and deteccion['raw_id'] == ultimo['raw_id']
                and track['equipo'] in (0, 1) and deteccion['equipo'] == track['equipo']
                and not deteccion.get('ocluido') and not ultimo.get('ocluido')
                and not deteccion.get('uniforme_contradictorio')
                and self.iou(ultimo['box'], deteccion['box']) >= .70)

    def evidencia_del_elegido(self, track, deteccion, frame):
        """Exige una apariencia distintiva cuando se pierde la continuidad local."""
        if not self.verificar_elegido or self.id_prioritario is None or track['id'] != self.id_prioritario:
            return True
        ultimo = track['historia'][-1]
        continuidad = (deteccion['raw_id'] >= 0 and deteccion['raw_id'] == ultimo['raw_id']
                       and frame == ultimo['frame'] + 1)
        consecutiva = continuidad and frame - ultimo['frame'] == 1
        propio = self.similitud_reid(track, deteccion)
        if not consecutiva and (deteccion.get('ocluido') or propio is None or propio < .86):
            return False
        if consecutiva and self.continuidad_limpia_del_elegido(track, deteccion, frame):
            return True
        if propio is None:
            return consecutiva
        rivales = [self.similitud_reid(t, deteccion) for t in self.tracks
                   if t is not track and t['id'] is not None and t['equipo'] == track['equipo']]
        rival = max((s for s in rivales if s is not None), default=-1.)
        if consecutiva:
            return propio >= .77 or rival - propio < .08
        return propio - rival >= .045

    def separar_elegido_del_fondo(self, track, detecciones, frame):
        """Recupera la caja del primer plano cuando el tracker mezcla jugadores."""
        if not self.verificar_elegido or track['id'] != self.id_prioritario or track['equipo'] not in (0, 1):
            return None
        ultimo = track['historia'][-1]
        if not track.get('espacio_valido', True) or not 1 <= frame - ultimo['frame'] <= 2:
            return None
        mezcla = next((d for d in detecciones if d['raw_id'] == ultimo['raw_id']
                       and d.get('ocluido') and d.get('equipo_fuerte')
                       and d['equipo'] == 1 - track['equipo']), None)
        if mezcla is None:
            return None
        grande = mezcla['box']
        alto = grande[3] - grande[1]
        dorsal = self.dorsal_confirmado(track)
        pie_previo = np.array([(ultimo['box'][0] + ultimo['box'][2]) / 2, ultimo['box'][3]])
        candidatos = []
        for d in detecciones:
            if (d['raw_id'] < 0 or d['raw_id'] == mezcla['raw_id'] or d['equipo'] != track['equipo']
                    or not d.get('equipo_fuerte') or d.get('uniforme_contradictorio')
                    or (d.get('dorsal_verificado') and dorsal is not None and d.get('dorsal') != dorsal)):
                continue
            caja = d['box']
            pie = np.array([(caja[0] + caja[2]) / 2, caja[3]])
            iou = self.iou(caja, grande)
            distancia = np.linalg.norm(pie - pie_previo)
            delante = caja[1] - grande[1] >= .15 * alto and distancia <= .12 * alto and iou >= .35
            al_costado = (d['raw_id'] not in self.propietarios_raw
                          and max(grande[0] - caja[0], caja[2] - grande[2]) >= .12 * alto
                          and abs(pie[1] - pie_previo[1]) <= .08 * alto
                          and distancia <= .25 * alto and iou >= .25)
            if delante or al_costado:
                candidatos.append(d)
        return candidatos[0] if len(candidatos) == 1 else None
