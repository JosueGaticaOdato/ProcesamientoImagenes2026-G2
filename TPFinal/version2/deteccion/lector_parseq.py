"""Adaptador opcional para reconocer dorsales con PARSeq y pesos locales. Usa OpenCV para preparar imagenes y conecta con el modelo cuando sus archivos y dependencias estan disponibles."""

import sys
from pathlib import Path

import cv2

from deteccion.regiones_apariencia import imagen_pil


CARPETA_PARSEQ = Path(__file__).resolve().parents[1] / 'modelos' / 'parseq_local'


class LectorPARSeq:
    def __init__(self, gpu=False):
        import torch
        from torchvision import transforms

        rutas = [str(CARPETA_PARSEQ / 'deps'), str(CARPETA_PARSEQ / 'fuentes')]
        sys.path[:0] = rutas
        try:
            from strhub.models.parseq.system import PARSeq
        finally:
            for ruta in rutas:
                sys.path.remove(ruta)

        pesos = torch.load(CARPETA_PARSEQ / 'dorsales.pt', map_location='cpu', weights_only=True)
        self.dispositivo = 'cuda' if gpu else 'cpu'
        self.modelo = PARSeq(**pesos['hiperparametros'])
        self.modelo.load_state_dict(pesos['pesos'], strict=True)
        self.modelo.to(self.dispositivo).eval()
        self.transformar = transforms.Compose([
            transforms.Resize(self.modelo.hparams.img_size, transforms.InterpolationMode.BICUBIC),
            transforms.ToTensor(),
            transforms.Normalize(0.5, 0.5),
        ])

    def leer(self, torso):
        """Exige acuerdo entre el torso completo y un recorte central."""
        import torch

        alto, ancho = torso.shape[:2]
        centro = torso[round(.06 * alto):round(.88 * alto),
                       round(.07 * ancho):round(.93 * ancho)]
        vistas = [self.transformar(imagen_pil(imagen)) for imagen in (torso, centro)]
        with torch.inference_mode():
            lote = torch.stack(vistas).to(self.dispositivo)
            textos, probabilidades = self.modelo.tokenizer.decode(self.modelo(lote).softmax(-1))
        numero = textos[0]
        if (numero == textos[1] and numero.isascii() and numero.isdecimal() and len(numero) <= 2
                and min(float(p.prod()) for p in probabilidades) >= .95):
            return numero
        return None
