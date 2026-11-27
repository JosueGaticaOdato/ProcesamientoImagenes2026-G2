"""Punto de entrada del análisis de video desde la raíz del proyecto."""

from pathlib import Path
from runpy import run_module
import sys


if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'version2'))
    run_module('video.procesamiento_video', run_name='__main__')
