"""Guarda metricas, trayectorias, pistas y configuracion de uniformes. Usa el modulo csv para tablas y json para diagnosticos y datos complementarios."""
import csv
import json


def guardar_diagnostico(carpeta, diagnostico, trayectorias, uniformes, pistas_locales):
    """Conserva el orden de las columnas y el formato de los archivos existentes."""
    guardar_csv(carpeta / 'metricas.csv', diagnostico)
    guardar_csv(carpeta / 'trayectorias.csv', trayectorias)
    if uniformes is not None:
        centros = None if uniformes.centros is None else uniformes.centros.tolist()
        (carpeta / 'uniformes.json').write_text(json.dumps(centros), encoding='utf-8')
    guardar_csv(carpeta / 'pistas_locales.csv', pistas_locales)


def guardar_csv(ruta, filas):
    if not filas:
        return
    with ruta.open('w', newline='', encoding='utf-8') as archivo:
        registro = csv.DictWriter(archivo, fieldnames=list(filas[0]))
        registro.writeheader()
        registro.writerows(filas)
