"""Consenso, propiedad y prioridad de lectura de dorsales."""
from collections import Counter


class DorsalesPistas:
    """Reglas internas de SeguimientoJugadores."""

    @staticmethod
    def dorsal_confirmado(track):
        if track.get('dorsal_fijo') is not None:
            return track['dorsal_fijo']
        votos = Counter(track.get('dorsales', []))
        if not votos:
            return None
        numero, cantidad = votos.most_common(1)[0]
        return numero if cantidad >= 3 and cantidad / sum(votos.values()) >= .8 else None

    def propietario_dorsal(self, equipo, numero):
        if equipo is None or numero is None:
            return None
        coincidencias = [t for t in self.tracks if t['id'] is not None and
                         t['equipo'] == equipo and self.dorsal_confirmado(t) == numero]
        return coincidencias[0] if len(coincidencias) == 1 else None

    def prioridad_dorsal(self, deteccion, frame):
        if self.id_prioritario is None:
            return 0, 0.
        objetivo = next((t for t in self.tracks if t['id'] == self.id_prioritario), None)
        if objetivo is None:
            return 0, 0.
        equipo = deteccion['equipo']
        if objetivo['equipo'] is not None and equipo != objetivo['equipo']:
            return 0, 0.
        ultima = objetivo['historia'][-1]
        gap = frame - ultima['frame']
        raw = deteccion['raw_id']
        similitud = self.similitud_reid(objetivo, deteccion)
        dorsal = self.dorsal_confirmado(objetivo)
        if (objetivo.get('espacio_valido', True) and gap <= 2
                and raw == ultima['raw_id'] and self.raw_coincide(objetivo, raw, frame)
                and self.iou(ultima['box'], deteccion['box']) >= .25
                and (similitud is None or similitud >= .65)):
            return (2, similitud or 0.) if dorsal is None else (0, 0.)
        if dorsal is None or equipo is None or (objetivo.get('espacio_valido', True) and gap <= 2):
            return 0, 0.
        propietario = self.propietarios_raw.get(raw)
        rival = next((t for t in self.tracks if t['id'] == propietario), None) if propietario is not None else None
        if rival is not None and rival is not objetivo and self.dorsal_confirmado(rival) not in (None, dorsal):
            return 0, 0.
        return (1, similitud) if similitud is not None and similitud >= .70 else (0, 0.)
