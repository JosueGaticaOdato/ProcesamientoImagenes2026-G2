"""Registra métricas por cuadro y tiempos de las etapas del pipeline."""

from time import perf_counter


class DiagnosticoCuadro:
    def __init__(self):
        self.inicio = perf_counter()
        self.tiempos = {}

    def etapa(self, nombre):
        fin = perf_counter()
        self.tiempos['ms_' + nombre] = (fin - self.inicio) * 1000
        self.inicio = fin

    def fila(self, indice, segundo, plano, seguimiento, cajas, detecciones, visibles,
             predicciones, duplicados, intentos, *, identidad_en_pausa=False):
        return dict(frame=indice, segundo_video=segundo, yolo=len(cajas.ids),
                    aptas_para_tracking=len(detecciones), confirmados_visibles=len(visibles),
                    ids_reservados=sum(t['id'] is not None for t in seguimiento.tracks),
                    recuperaciones=seguimiento.recuperaciones, camara_compensada=plano.matriz is not None,
                    cambio_de_plano=plano.cambio or plano.corte, primer_plano=plano.cercano,
                    predicciones=len(predicciones), duplicados_descartados=duplicados,
                    mascaras_persona=sum(d.get('mascara_persona', False) for d in detecciones),
                    apariencias_dudosas=sum(d.get('apariencia_dudosa', False) for d in detecciones),
                    candidatos_bpbreid=sum(d.get('similitud_bpbreid') is not None for d in detecciones),
                    recuperado_bpbreid=(seguimiento.reaparicion is not None
                        and any(seguimiento.reaparicion.raw_autorizado_partes == d['raw_id']
                                and d['jugador_id'] == seguimiento.id_prioritario for d in visibles)),
                    perfiles_piernas=sum(d.get('perfil_piernas') is not None for d in detecciones),
                    colores_zapatillas=sum(d.get('color_zapatillas') is not None for d in detecciones),
                    identidad_en_pausa=identidad_en_pausa,
                    rechazos_piernas=len(seguimiento.rechazos_piernas),
                    intentos_ocr=intentos, lecturas_ocr=sum(d['dorsal_lectura'] is not None for d in detecciones),
                    ids_con_dorsal=sum(seguimiento.dorsal_confirmado(t) is not None
                                       for t in seguimiento.tracks if t['id'] is not None),
                    **self.tiempos)
