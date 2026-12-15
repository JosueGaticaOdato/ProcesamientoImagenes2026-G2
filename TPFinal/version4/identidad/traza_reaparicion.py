"""Evidencia y decisiones de un cuadro, sin guardar descriptores ni imágenes."""

class TrazaReaparicion:
    def __init__(self, objetivo, detecciones, frame):
        self.ultimo_frame = objetivo['historia'][-1]['frame'] if objetivo is not None else None
        self.fase = 'seleccion'
        self.candidatos = {
            d['raw_id']: dict(
                pista=int(d['raw_id']), caja=[float(v) for v in d['box']],
                confianza=float(d['confianza']), equipo=d['equipo'],
                solape=float(d.get('solape', 0.)), dorsal=d.get('dorsal'),
                dorsal_confirmado=d.get('dorsal_verificado', False),
                edad_osnet=frame - d['reid_frame'] if d.get('reid_frame') is not None else None,
                similitud=None, rival=None, motivo='sin_evaluar',
            )
            for d in detecciones
        }

    def candidato(self, raw, **datos):
        if raw in self.candidatos:
            self.candidatos[raw].update(datos)
