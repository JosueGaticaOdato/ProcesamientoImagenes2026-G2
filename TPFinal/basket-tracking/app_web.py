"""Punto de entrada de la interfaz web local. Python delega el servidor HTTP y la aplicacion al modulo interfaz/servidor_local.py."""
import sys
from runpy import run_module

if __name__ == "__main__":
    run_module("interfaz.servidor_local", run_name="__main__")
else:
    from interfaz import servidor_local
    sys.modules[__name__] = servidor_local
