"""Busca y lee digitos en recortes del torso. Usa OpenCV y NumPy para preparar imagenes y EasyOCR como motor OCR opcional; puede delegar a PARSeq."""
import warnings
from pickle import UnpicklingError

import cv2
import numpy as np


class LectorDorsal:
    """Limita la detección y lectura de texto a dorsales de uno o dos dígitos."""

    def __init__(self, gpu=False, activo=True, usar_parseq=False):
        self.reader = None
        self.parseq = None
        if activo:
            try:
                import easyocr
                self.reader = easyocr.Reader(['en'], gpu=gpu)
            except (ImportError, OSError, RuntimeError) as error:
                warnings.warn(f'OCR desactivado: {error}. Instalar easyocr para leer dorsales.')
            if usar_parseq:
                from deteccion.lector_parseq import CARPETA_PARSEQ, LectorPARSeq

                if (CARPETA_PARSEQ / 'dorsales.pt').is_file():
                    try:
                        self.parseq = LectorPARSeq(gpu=gpu)
                        print('PARSeq: respaldo para dorsales activo.', flush=True)
                    except (ImportError, OSError, RuntimeError, ValueError, UnpicklingError) as error:
                        warnings.warn(f'PARSeq no disponible: {error}.')

    @property
    def disponible(self):
        return self.reader is not None or self.parseq is not None

    @staticmethod
    def filtrar_lecturas(resultados, altura_imagen):
        candidatos = []
        for poligono, texto, confianza in resultados:
            puntos = np.asarray(poligono)
            proporcion_alto = np.ptp(puntos[:, 1]) / altura_imagen
            if texto.isdigit() and 1 <= len(texto) <= 2 and confianza >= .85 and proporcion_alto >= .20:
                candidatos.append(texto)
        # Varios numeros en la region no constituyen una lectura fiable.
        return candidatos[0] if len(candidatos) == 1 else None

    def leer(self, torso):
        if torso is None or torso.shape[1] < 18 or torso.shape[0] < 24:
            return None
        numero = self.leer_easyocr(torso) if self.reader is not None else None
        return self.parseq.leer(torso) if numero is None and self.parseq is not None else numero

    def leer_easyocr(self, torso):
        ampliado = cv2.resize(torso, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
        resultados = self.reader.readtext(ampliado, allowlist='0123456789', detail=1,
                                          paragraph=False, canvas_size=512)
        return self.filtrar_lecturas(resultados, ampliado.shape[0])

    def leer_busqueda(self, torso):
        """Segunda lectura sobre la camiseta central, donde el dorsal frontal ocupa menos píxeles."""
        if torso is None:
            return None
        numero = self.leer(torso)
        if numero is not None:
            return numero
        alto, ancho = torso.shape[:2]
        return self.leer(torso[round(.10 * alto):round(.78 * alto),
                               round(.08 * ancho):round(.92 * ancho)])

    def leer_individual(self, torso, perfil=None):
        """Reintenta una vez con contraste local y el centro del uniforme."""
        numero = self.leer(torso)
        if numero is not None or torso is None or self.reader is None:
            return numero
        alto, ancho = torso.shape[:2]
        centro = torso[round(.08 * alto):round(.85 * alto), round(.08 * ancho):round(.92 * ancho)]
        if min(centro.shape[:2]) < 16:
            return None
        gris = cv2.cvtColor(centro, cv2.COLOR_BGR2GRAY)
        contraste = cv2.createCLAHE(clipLimit=2., tileGridSize=(4, 4)).apply(gris)
        # En la segunda pasada normalizar dígitos claros sobre fondo oscuro.
        if perfil is not None and perfil.oscuro and np.median(gris) < 128:
            contraste = cv2.bitwise_not(contraste)
        return self.leer_easyocr(contraste)
