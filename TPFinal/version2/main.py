"""Punto de entrada de consola. Python ejecuta el coordinador de procesamiento de video ubicado en video/procesamiento_video.py."""
import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("video.procesamiento_video", run_name="__main__")
else:
    from video import procesamiento_video
    sys.modules[__name__] = procesamiento_video
