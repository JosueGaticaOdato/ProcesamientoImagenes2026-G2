"""Convierte recortes en evidencia de equipo, apariencia y dorsal."""

import numpy as np

from deteccion.consenso_dorsales import ControlDorsales
from deteccion.lector_dorsal import LectorDorsal
from deteccion.descriptor_apariencia import apariencia_camiseta, descriptor_rapido
from equipos.uniformes_partido import clasificar_uniforme_azul_blanco
from identidad.reaparicion_individual import SOLAPE_LIMPIO
from identidad.reidentificacion_bpbreid import PESOS_BPBREID, ReidentificadorPorPartes
from identidad.reidentificacion_osnet import Reidentificador, RUTA_PESOS
from video.configuracion import INTERVALO_OCR, INTERVALO_REID, MAX_OCR_POR_TURNO


INTERVALO_BUSQUEDA_BPBREID = 3


class EvidenciaVisual:
    """Mantiene cachés y consenso propios de una corrida de tracking."""

    def __init__(self, opciones, fps, dispositivo, uniformes):
        self.fps = fps
        self.uniformes = uniformes
        self.azul_blanco = opciones.uniformes_azul_blanco
        self.seleccion = opciones.individual or opciones.equipo
        self.individual = opciones.individual
        self.vistos_limpios = set()
        usar_osnet = RUTA_PESOS.is_file() and not opciones.sin_reid
        if opciones.cruces_largos and not usar_osnet:
            raise ValueError('La recuperación de cruces largos requiere los pesos de OSNet.')
        self.osnet = Reidentificador(dispositivo) if usar_osnet else None
        self.bpbreid = None
        if self.individual and not opciones.sin_reid and not getattr(opciones, 'sin_bpbreid', False):
            if PESOS_BPBREID.is_file():
                self.bpbreid = ReidentificadorPorPartes(dispositivo)
                print('BPBreID HRNet-W32 de Occluded-Duke activo.', flush=True)
            else:
                print('Sin pesos BPBreID. Se usará la recuperación habitual.', flush=True)
        self.cache_reid = {}
        self.lector = LectorDorsal(gpu=dispositivo == 'cuda', activo=opciones.verificar_dorsales)
        self.dorsales = ControlDorsales(max_edad=max(30, int(fps * 5)), separacion=max(1, int(fps / 10)))
        self.intervalo_ocr = INTERVALO_OCR // MAX_OCR_POR_TURNO if self.seleccion else INTERVALO_OCR
        self.tope_ocr = 1 if self.seleccion else MAX_OCR_POR_TURNO

    def reiniciar_tras_corte(self):
        for raw in self.vistos_limpios:
            self.dorsales.descartar(raw)
        self.vistos_limpios.clear()
        self.cache_reid.clear()

    def actualizar_embeddings(self, recortes, indice, refrescar=False):
        if self.osnet is not None:
            if self.seleccion:
                for r in recortes:
                    if r.ocluido or r.apariencia_dudosa:
                        self.cache_reid.pop(r.raw_id, None)
            candidatos = [r for r in recortes if not r.ocluido and not r.apariencia_dudosa and 'cuerpo' in r.regiones
                          and (not self.individual or r.solape <= SOLAPE_LIMPIO)
                          and (refrescar or vencido(self.cache_reid, r.raw_id, indice, INTERVALO_REID))]
            extraer_en_lotes(candidatos, indice, self.cache_reid, self.osnet.extraer,
                             lambda r: r.regiones['cuerpo'])

    def describir(self, recorte):
        r = recorte
        partes = {}
        for nombre, region in r.regiones.items():
            if nombre == 'dorsal':
                continue
            mascara = (r.mascaras_regiones or {}).get(nombre)
            if mascara is not None and np.count_nonzero(mascara) < max(12, .15 * mascara.size):
                continue
            partes[nombre] = descriptor_rapido(region, r.fondo_hsv, franjas=3 if nombre == 'cuerpo' else 1,
                                              mascara=mascara)
        vector, histograma, paleta = apariencia_camiseta(r.camiseta, r.fondo_hsv, mascara=r.mascara_camiseta)
        contradictorio = False
        if self.azul_blanco:
            torso = clasificar_uniforme_azul_blanco(r.camiseta)
            equipo, fuerte = clasificar_uniforme_azul_blanco(
                r.camiseta, devolver_confianza=True, shorts=r.regiones.get('shorts'))
            contradictorio = torso in (0, 1) and equipo is None
        else:
            equipo, fuerte = self.uniformes.clasificar(r.camiseta, fondo=r.fondo_hsv)
        reid_frame, reid = (None, None) if r.apariencia_dudosa else self.cache_reid.get(r.raw_id, (None, None))
        return dict(box=r.caja.copy(), raw_id=r.raw_id, confianza=r.confianza,
                    vector=vector, histograma=histograma, paleta_camiseta=paleta, partes=partes,
                    equipo=equipo, equipo_fuerte=fuerte, uniforme_contradictorio=contradictorio,
                    dorsal=None, dorsal_lectura=None, dorsal_verificado=False,
                    reid=reid, reid_frame=reid_frame,
                    ocluido=r.ocluido, solape=r.solape, perfil_piernas=r.perfil_piernas,
                    color_zapatillas=r.color_zapatillas, apariencia_dudosa=r.apariencia_dudosa,
                    mascara_persona=r.mascara_camiseta is not None)

    def leer_dorsales(self, detecciones, recortes, indice, prioridad):
        candidatos, imagenes = [], {}
        if self.lector.disponible and indice % self.intervalo_ocr == 0:
            for d, r in zip(detecciones, recortes):
                if (r.raw_id >= 0 and r.raw_id not in imagenes and not r.ocluido and not r.apariencia_dudosa
                        and (not self.individual or r.solape <= SOLAPE_LIMPIO) and 'dorsal' in r.regiones and d['equipo'] in (0, 1) and d['equipo_fuerte']):
                    candidatos.append(d)
                    imagenes[r.raw_id] = r.regiones['dorsal']
        intentos = self.dorsales.elegir(candidatos, indice, self.tope_ocr, prioridad)
        for d in intentos:
            raw = d['raw_id']
            lectura = self.lector.leer(imagenes[raw])
            d['dorsal_lectura'] = lectura
            self.dorsales.registrar(raw, lectura, indice)
        for d in detecciones:
            if (not d['ocluido'] and not d['apariencia_dudosa']
                    and (not self.individual or d['solape'] <= SOLAPE_LIMPIO)):
                dorsal = self.dorsales.confirmado(d['raw_id'], indice, reciente=self.dorsales.separacion)
                d.update(dorsal=dorsal, dorsal_verificado=dorsal is not None)
        return len(intentos)

    def obtener(self, recortes, indice, seguimiento):
        if self.individual:
            limpios = {r.raw_id for r in recortes
                       if r.raw_id >= 0 and r.solape <= SOLAPE_LIMPIO and not r.apariencia_dudosa}
            for raw in self.vistos_limpios - limpios:
                self.cache_reid.pop(raw, None)
                self.dorsales.descartar(raw)
            self.vistos_limpios = limpios
        refrescar = seguimiento.refrescar_reid_del_elegido(recortes, indice)
        self.actualizar_embeddings(recortes, indice, refrescar)
        detecciones = [self.describir(r) for r in recortes]
        intentos = self.leer_dorsales(detecciones, recortes, indice,
                                      seguimiento.prioridad_dorsal if self.seleccion else None)
        if (refrescar and self.bpbreid is not None
                and (indice % INTERVALO_BUSQUEDA_BPBREID == 0 or seguimiento.reaparicion.candidato is not None)):
            self.bpbreid.puntuar_reaparicion(detecciones, recortes, seguimiento, indice)
        # IDs negativos de YOLO se crean otra vez en cada cuadro.
        for raw_id, (ultimo, _) in list(self.cache_reid.items()):
            if raw_id < 0 or (indice % 300 == 0 and indice - ultimo > max(300, self.fps * 15)):
                del self.cache_reid[raw_id]
        if indice % 300 == 0:
            self.dorsales.limpiar(indice)
        return detecciones, intentos


def vencido(cache, raw_id, indice, intervalo):
    return raw_id not in cache or indice - cache[raw_id][0] >= intervalo


def extraer_en_lotes(candidatos, indice, cache, extraer, imagen):
    for primero in range(0, len(candidatos), 8):
        lote = candidatos[primero:primero + 8]
        for registro, vector in zip(lote, extraer([imagen(r) for r in lote])):
            cache[registro.raw_id] = indice, vector
