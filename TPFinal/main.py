"""Punto de entrada desde la raiz del proyecto. Usa pathlib y runpy para localizar y ejecutar el coordinador de video dentro de version2/."""

from pathlib import Path
from runpy import run_module
import sys


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'version2'))
    run_module('video.procesamiento_video', run_name='__main__')
