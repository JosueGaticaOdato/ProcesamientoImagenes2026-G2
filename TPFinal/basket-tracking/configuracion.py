"""Constantes agrupadas por tecnología y subsistema del pipeline.

Los umbrales son heurísticos calibrados para el material del proyecto; pueden
requerir ajuste al cambiar de partido, resolución o frecuencia de cuadros.
"""

from pathlib import Path

RAIZ_PROYECTO = Path(__file__).resolve().parent

# Python y archivos locales
# ---------------------------------------------------------------------------
# Fallbacks de la corrida de prueba; la interfaz web envía estos datos por trabajo.
VIDEO_PREDETERMINADO = 'videorecortado2.mp4'
SEGUNDO_INICIO_PREDETERMINADO = 23
SALIDA_PREDETERMINADA = 'resultado_equipos_mejorado.mp4'
DURACION_PREDETERMINADA_SEGUNDOS = 12
# Rutas de modelos auxiliares; cada modelo se carga solo si su función está activa.
RUTA_PESOS_OSNET = RAIZ_PROYECTO / 'modelos' / 'osnet_x025_msmt17.pth'
RUTA_PESOS_POSE = RAIZ_PROYECTO / 'modelos' / 'yolo11s-pose.pt'
RUTA_MODELOS_PARSEQ = RAIZ_PROYECTO / 'modelos' / 'parseq_local'

# OpenCV: video y geometría de cancha
# ---------------------------------------------------------------------------
# Un hilo evita competir con los pools de PyTorch durante inferencia.
HILOS_OPENCV = 1
# El filtro de piso se activa para reducir detecciones fuera de la superficie de juego.
FILTRAR_PISO_CANCHA = True
# Umbral de diferencia de imagen para considerar un cambio fuerte al propagar anclajes.
CAMBIO_IMAGEN_CALIBRACION = 35.0
# Muestreo de referencias cerca de 15 cuadros/s; balancea precisión y trabajo óptico.
FRECUENCIA_MUESTREO_REFERENCIAS = 15
# Imagen reducida de 160x90 para comparar cambios visuales con bajo costo.
TAMANO_PREVIEW_REFERENCIA = (160, 90)
# Dimensiones métricas aproximadas de la cancha usada para la proyección.
DIMENSION_CANCHA_METROS = (28.0, 15.0)
# Cuadrícula de dos metros conserva detalle espacial sin fragmentar las métricas.
LADO_ZONA_METROS = 2
# Escala de dibujo que mantiene recorrido y cancha legibles en el PNG exportado.
PIXELES_POR_METRO = 21
# Desvío estándar del suavizado del calor, expresado en metros de cancha.
SUAVIZADO_CALOR_METROS = 0.65
# Se atenúan valores muy bajos y se limita el alpha para conservar visible la cancha.
UMBRAL_CALOR = 0.10
ALFA_CALOR_ESCALA = 1.1
ALFA_CALOR_MAXIMA = 0.85

# Ultralytics YOLO y BoT-SORT
# ---------------------------------------------------------------------------
# 640 píxeles da detalle suficiente para jugadores manteniendo inferencia práctica.
TAMANO_IMAGEN_YOLO = 640
# Umbral bajo conserva detecciones débiles para la segunda etapa de BoT-SORT.
CONFIANZA_TRACKING = 0.10
RUTA_MODELO_YOLO = RAIZ_PROYECTO / 'yolo11s.pt'
RUTA_TRACKER = RAIZ_PROYECTO / 'botsort_jugadores.yaml'
# Pose se usa en modo individual para delimitar torso y partes inferiores.
USAR_POSE_POR_DEFECTO = True

# OCR: EasyOCR y PARSeq
# ---------------------------------------------------------------------------
# En modo grupal se consulta cada 30 cuadros; individual adapta la frecuencia al FPS.
INTERVALO_OCR_CUADROS = 30
# Dos recortes como máximo acotan la latencia por turno en escenas concurridas.
MAX_OCR_POR_TURNO = 2
# El OCR grupal parte apagado; el seguimiento individual puede habilitarlo.
OCR_ACTIVO_POR_DEFECTO = False

# OpenCV: clasificación de uniformes por HSV y CIELAB
# ---------------------------------------------------------------------------
# Confianza 0.25 recoge muestras amplias durante el aprendizaje inicial de camisetas.
CONFIANZA_APRENDIZAJE_UNIFORME = 0.25
# Veinte segundos ofrecen variedad de posiciones sin analizar todo el partido.
SEGUNDOS_APRENDIZAJE_UNIFORMES = 20
# Tope de 80 recortes limita memoria/tiempo y mantiene variedad suficiente.
MAX_MUESTRAS_UNIFORMES = 80
# Resolución de histograma: 18 tonos y 8 niveles de saturación.
HSV_BINS = (18, 8)
SIMILITUD_HSV_MINIMA = 0.40
MARGEN_HSV = 0.02
# Menor peso de luminosidad ayuda ante cambios de luz y reflejos del gimnasio.
PESO_LAB = (0.55, 1.0, 1.0)
# El preset aplica reglas calibradas al partido azul/blanco y queda apagado por defecto.
UNIFORMES_AZUL_BLANCO_POR_DEFECTO = False

# PyTorch y SigLIP / UMAP
# ---------------------------------------------------------------------------
# Modelo remoto cargado únicamente al activar SigLIP por su costo y descarga.
MODELO_SIGLIP = 'google/siglip-base-patch16-224'
# Recalcular cada 15 cuadros evita inferencias redundantes entre apariencias estables.
INTERVALO_SIGLIP_CUADROS = 15
SIMILITUD_SIGLIP_MINIMA = 0.50
MARGEN_SIGLIP = 0.01
FACTOR_DISTANCIA_SIGLIP = 2.5
# Ajustes del agrupamiento alternativo: 3 componentes y 15 vecinos retienen estructura
# local; distancia cero favorece grupos compactos.
UMAP_COMPONENTES = 3
UMAP_VECINOS = 15
UMAP_DISTANCIA_MINIMA = 0.0

# PyTorch y OSNet: reidentificación visual
# ---------------------------------------------------------------------------
# Inferencia cada diez cuadros da evidencia reciente sin ejecutar OSNet en cada cuadro.
INTERVALO_REID_CUADROS = 10
# No iniciar OSNet si faltan sus pesos locales.
REID_REQUIERE_PESOS_LOCALES = True

# Identidad individual y descriptores regionales
# ---------------------------------------------------------------------------
# La camiseta se compara aparte; pesos inferiores distinguen compañeros del mismo equipo.
PESOS_REGIONES = {'shorts': 0.40, 'short_lateral': 0.15, 'medias': 0.20, 'zapatillas': 0.25}
# Con pose fiable, torso domina y cabeza/partes inferiores complementan la comparación.
PESOS_POSE = {'torso': 0.34, 'cabeza': 0.10, 'short': 0.20, 'media': 0.16, 'zapatilla': 0.20}
# Umbrales de similitud: valores menores se tratan como evidencia contradictoria.
MIN_APARIENCIA = 0.45
MIN_OSNET = 0.40
# Ocho contradicciones observables consecutivas hacen pasar la identidad a perdida.
MAX_CONTRADICCIONES = 8
# La predicción espacial se limita a medio segundo para no prolongar una pista incierta.
SEGUNDOS_PREDICCION = 0.50
# Ventana del cruce: después se exige más respaldo visual para transferir la identidad.
SEGUNDOS_CRUCE = 1.5
# IoU hasta .12 se considera caja limpia; .35 marca solape parcial relevante.
SOLAPE_LIMPIO = 0.12
SOLAPE_PARCIAL = 0.35
# Permite continuidad del mismo ID tras una interrupción corta de detección.
SEGUNDOS_RETORNO_MISMO_ID = 0.30
# Retiene brevemente el líder para acumular votos y reduce cambios por un cuadro aislado.
SEGUNDOS_RESERVA_LIDER = 0.25
# Exige observación estable antes de incorporar nuevas vistas a la galería.
SEGUNDOS_ESTABILIZACION = 0.85
# Etiquetas de estados internos que la vista web muestra al usuario.
ESTADOS_SEGUIMIENTO = {
    'seleccion': 'Sin identificar', 'visible': 'Jugador visible', 'solape': 'Solape parcial',
    'cruce': 'Verificando trayectoria en el cruce', 'buscando': 'Buscando al jugador',
    'confirmando': 'Confirmando reaparicion', 'dorsal_ambiguo': 'Dorsal ambiguo',
    'apariencia_ambigua': 'Buscando al jugador', 'fuera_de_camara': 'Fuera de camara (probable)',
    'corte': 'Buscando tras el corte',
}

# Servidor web y presentación
# ---------------------------------------------------------------------------
# Extensiones de video aceptadas por el selector/carga web.
EXTENSIONES_VIDEO = frozenset({'.mp4', '.mkv', '.mov', '.avi', '.webm', '.m4v', '.ts'})
# Lista cerrada de artefactos que el servidor permite descargar por HTTP.
ARCHIVOS_RESULTADO = frozenset({
    'video.mp4', 'visor.mp4', 'recorrido_individual.png', 'mapa_calor_individual.png',
    'estadisticas_individual.json', 'jugador_refinado.csv', 'trayectorias.csv',
    'metricas.csv', 'recortes_jugador.zip',
})
MENSAJE_SIN_ESPACIO = 'No hay espacio suficiente en el disco para guardar el análisis.'
# Gris representa detecciones sin equipo; colores BGR identifican equipos y árbitros.
COLOR_SIN_EQUIPO = (160, 160, 160)
COLORES_EQUIPOS = ((255, 0, 0), (0, 0, 255), (0, 220, 220))
