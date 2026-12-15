"""Rutas y tipos de archivo usados por la interfaz local."""

from video.configuracion import VERSION


PROYECTO = VERSION.parent
ESTATICOS = VERSION / 'web'
VIDEOS = {'.mp4', '.mkv', '.mov', '.avi', '.webm', '.m4v', '.ts'}
RESULTADOS = {'video.mp4', 'visor.mp4', 'recorrido_individual.png', 'mapa_calor_individual.png',
              'estadisticas_individual.json', 'jugador_refinado.csv', 'trayectorias.csv', 'metricas.csv', 'pistas_locales.csv',
              'diagnostico.json', 'resumen_tracking.json', 'uniformes.json',
              'video_depuracion.mp4', 'visor_depuracion.mp4', 'reaparicion.jsonl'}


def ruta_resultado(carpeta, nombre):
    return (carpeta if nombre in ('video.mp4', 'visor.mp4') else carpeta / 'video') / nombre
