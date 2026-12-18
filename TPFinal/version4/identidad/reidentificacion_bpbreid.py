"""Compara partes visibles del jugador elegido con BPBreID de Occluded-Duke."""

from pathlib import Path

import cv2
import numpy as np
import torch

from identidad.reaparicion_individual import SOLAPE_CONTINUIDAD, SOLAPE_LIMPIO, candidato_apto


PESOS_BPBREID = Path(__file__).resolve().parents[1] / 'modelos' / 'bpbreid_occluded_duke_hrnet32.pt'


class ReidentificadorPorPartes:
    """Carga el modelo de inferencia y fija una referencia del clic o primera vista clara."""

    def __init__(self, dispositivo, ruta=PESOS_BPBREID):
        self.dispositivo = dispositivo
        self.modelo = torch.jit.load(str(ruta), map_location=dispositivo).eval()
        self.media = torch.tensor([.485, .456, .406], device=dispositivo).view(1, 3, 1, 1)
        self.desviacion = torch.tensor([.229, .224, .225], device=dispositivo).view(1, 3, 1, 1)
        self.referencia = None

    def extraer(self, imagenes):
        rgb = [cv2.cvtColor(cv2.resize(imagen, (128, 384)), cv2.COLOR_BGR2RGB) for imagen in imagenes]
        lote = torch.from_numpy(np.stack(rgb)).permute(0, 3, 1, 2).to(self.dispositivo).float() / 255
        with torch.inference_mode():
            partes, visibles = self.modelo((lote - self.media) / self.desviacion)
        return zip(partes.cpu().numpy(), visibles.cpu().numpy())

    def registrar_referencia(self, jugador, recortes):
        if jugador is None or self.referencia is not None:
            return
        for recorte in recortes:
            cuerpo = recorte.regiones.get('cuerpo')
            if (recorte.raw_id == jugador['raw_id'] and cuerpo is not None and recorte.confianza >= .50
                    and not recorte.apariencia_dudosa and recorte.solape <= SOLAPE_LIMPIO):
                referencia = next(self.extraer([cuerpo]))
                if np.count_nonzero(referencia[1]) >= 2:
                    self.referencia = referencia
                return

    def puntuar_reaparicion(self, detecciones, recortes, seguimiento, frame):
        objetivo = seguimiento.elegido()
        if objetivo is None or self.referencia is None:
            return
        dorsal = seguimiento.dorsal_confirmado(objetivo)
        candidatos = [(d, r.regiones['cuerpo']) for d, r in zip(detecciones, recortes)
                      if 'cuerpo' in r.regiones and not d['apariencia_dudosa']
                      and candidato_apto(d, objetivo['equipo'], dorsal, solape_maximo=SOLAPE_CONTINUIDAD)
                      and not seguimiento.salto_a_pista_ajena(objetivo, d, frame)]
        for primero in range(0, len(candidatos), 4):
            lote = candidatos[primero:primero + 4]
            perfiles = self.extraer([imagen for _, imagen in lote])
            for (deteccion, _), perfil in zip(lote, perfiles):
                deteccion['similitud_bpbreid'] = similitud_partes(self.referencia, perfil)


def similitud_partes(referencia, perfil):
    """Promedia el coseno de las partes visibles en ambos recortes."""
    partes_ref, visibles_ref = referencia
    partes, visibles = perfil
    comunes = visibles_ref & visibles
    if np.count_nonzero(comunes) < 2:
        return None
    return float(np.sum(partes_ref[comunes] * partes[comunes], axis=1).mean())
