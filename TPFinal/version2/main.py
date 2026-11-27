"""Entrada compatible para video.procesamiento_video."""
import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("video.procesamiento_video", run_name="__main__")
else:
    from video import procesamiento_video
    sys.modules[__name__] = procesamiento_video
