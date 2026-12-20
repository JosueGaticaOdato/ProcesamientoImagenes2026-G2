"""Define y valida opciones de linea de comandos para video, intervalo y modos de analisis. Usa argparse y utilidades matematicas estandar de Python."""
import argparse
from math import isfinite


def parsear_opciones(video, segundo_inicio):
    parser = argparse.ArgumentParser(description='Tracking desde un segmento del video')
    parser.add_argument('--inicio', type=float)
    parser.add_argument('--video', default=video)
    parser.add_argument('--interfaz', action='store_true',
                        help='Elegir el video y el intervalo en una ventana de análisis individual')
    parser.add_argument('--individual', action='store_true',
                        help='Elegir un jugador una vez y exportar su recorrido')
    parser.add_argument('--equipo', action='store_true',
                        help='Elegir un jugador y seguir a todos los de su equipo')
    parser.add_argument('--seleccion', nargs=2, type=float, metavar=('X', 'Y'),
                        help='Seleccionar al jugador en el primer cuadro con coordenadas relativas entre 0 y 1')
    parser.add_argument('--avance-web', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--dispositivo', choices=('auto', 'cpu', 'cuda'), default='auto',
                        help='Dispositivo de inferencia (por defecto: GPU disponible o CPU)')
    parser.add_argument('--nombre-jugador', default='', help='Nombre opcional para el recuadro individual')
    parser.add_argument('--mostrar-caracteristicas', action='store_true',
                        help='Incluir las caracteristicas del jugador en el video individual')
    parser.add_argument('--uniformes-azul-blanco', action='store_true',
                        help='Usar la calibración específica del partido de prueba')
    parser.add_argument('--camara-fija', action='store_true',
                        help='Mantener la calibracion en una toma sin paneo, zoom ni cortes')
    parser.add_argument('--excluir-franja-inferior', type=float,
                        help='Porcentaje inferior ocupado por graficos de TV (p. ej., 15)')
    parser.add_argument('--calibracion', help='JSON de referencias de cancha para otro video')
    duracion = parser.add_mutually_exclusive_group()
    duracion.add_argument('--segundos', type=float,
                          help='Duracion; el modo individual llega hasta el final por defecto')
    duracion.add_argument('--minutos', type=float,
                          help='Duracion en minutos desde --inicio; 0 sigue hasta el final')
    parser.add_argument('--sin-ocr', action='store_true', help='Prueba rapida sin lectura de dorsales')
    parser.add_argument('--verificar-dorsales', action='store_true', help='Validar identidad con consenso OCR, con presupuesto limitado')
    parser.add_argument('--siglip', action='store_true', help='Apariencia profunda; mucho mas lento en CPU')
    parser.add_argument('--sin-reid', action='store_true', help='Solo color y textura, sin OSNet')
    parser.add_argument('--sin-pose', action='store_true', help='Usar regiones fijas en el seguimiento individual')
    parser.add_argument('--cruces-largos', action='store_true',
                        help='Probar recuperación de hasta tres segundos con OSNet')
    parser.add_argument('--salida', default='diagnostico_tracking.mp4')
    opciones = parser.parse_args()
    if opciones.inicio is None:
        opciones.inicio = 0 if opciones.interfaz else segundo_inicio
    if opciones.minutos is not None:
        opciones.segundos = opciones.minutos * 60
    tiempos = [v for v in (opciones.inicio, opciones.segundos) if v is not None]
    if any(not isfinite(v) or v < 0 for v in tiempos):
        parser.error('Inicio y duración deben ser números finitos mayores o iguales a cero')
    if opciones.interfaz:
        opciones.individual = True
    if opciones.individual and opciones.equipo:
        parser.error('--individual y --equipo son modos incompatibles')
    if opciones.seleccion is not None and (not (opciones.individual or opciones.equipo)
            or any(not 0 <= v < 1 for v in opciones.seleccion)):
        parser.error('--seleccion requiere modo individual o por equipo y coordenadas entre 0 y 1')
    if opciones.equipo and opciones.seleccion is None:
        parser.error('--equipo requiere --seleccion X Y')
    if opciones.sin_ocr and opciones.verificar_dorsales:
        parser.error('--sin-ocr y --verificar-dorsales son opciones incompatibles')
    if opciones.camara_fija and not opciones.individual:
        parser.error('--camara-fija requiere --individual')
    if opciones.mostrar_caracteristicas and not opciones.individual:
        parser.error('--mostrar-caracteristicas requiere --individual')
    if opciones.excluir_franja_inferior is not None and not 0 <= opciones.excluir_franja_inferior < 50:
        parser.error('--excluir-franja-inferior debe estar entre 0 y 50 por ciento, sin incluir 50')
    if opciones.excluir_franja_inferior and not opciones.individual:
        parser.error('--excluir-franja-inferior requiere --individual')
    if opciones.calibracion and not opciones.individual:
        parser.error('--calibracion requiere --individual')
    if opciones.cruces_largos and (not opciones.individual or opciones.sin_reid or opciones.siglip):
        parser.error('--cruces-largos requiere --individual y OSNet activo')
    if opciones.interfaz:
        from interfaz.configuracion_escritorio import configurar_video

        seleccion = configurar_video(opciones.video, opciones.inicio, opciones.segundos, opciones.salida,
                                      permitir_ocr=not opciones.sin_ocr)
        if seleccion is None:
            raise SystemExit(0)
        opciones.video, opciones.inicio, opciones.segundos, opciones.salida, opciones.verificar_dorsales = seleccion
    return opciones
