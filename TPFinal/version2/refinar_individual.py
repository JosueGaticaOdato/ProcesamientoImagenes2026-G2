"""Entrada compatible para video.refinado_individual."""
import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("video.refinado_individual", run_name="__main__")
else:
    from video import refinado_individual
    sys.modules[__name__] = refinado_individual
