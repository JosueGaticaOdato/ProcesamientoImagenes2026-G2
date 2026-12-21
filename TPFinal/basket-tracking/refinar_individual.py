"""Punto de entrada para refinar una exportacion individual. Python delega la ejecucion al modulo video/refinado_individual.py."""
import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("video.refinado_individual", run_name="__main__")
else:
    from video import refinado_individual
    sys.modules[__name__] = refinado_individual
