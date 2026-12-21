"""Coordina lectura del video, deteccion, clasificacion de uniformes, asociacion de identidades, proyeccion y exportacion. Integra OpenCV, NumPy, PyTorch, YOLO de Ultralytics y modulos internos."""
import cv2
import base64
import json
import torch
import numpy as np
from time import perf_counter

from functools import partial
from pathlib import Path
from deteccion.jugadores import DetectorJugadores, posible_jugador as filtrar_jugador
from deteccion.jugadores import distancia_al_contorno, motivo_rechazo_cancha
from identidad.seguimiento_jugadores import SeguimientoJugadores
from identidad.seguimiento_individual import ESTADOS, SOLAPE_LIMPIO, SeguimientoIndividual
from cancha.deteccion_piso import obtener_contorno_cancha, pies_sobre_piso
from deteccion.lector_dorsal import LectorDorsal
from deteccion.pose_individual import PoseIndividual
from deteccion.regiones_apariencia import descriptor_rapido, recortar_camiseta, recortes_persona
from equipos.aprendizaje_video import aprender_uniformes_video
from equipos.clasificacion_siglip import obtener_caracteristicas, obtener_histograma_hsv
from equipos.uniformes_partido import clasificar_uniforme_azul_blanco
from equipos.uniformes import color_central
from equipos.verificacion_torso import perfil_central, uniforme_arbitral
from interfaz.presentacion_equipos import dibujar_jugador as rotular_jugador
from video.movimiento_camara import MovimientoCamara
from video.opciones import parsear_opciones
from video.exportacion import guardar_diagnostico
from identidad.reidentificacion_osnet import Reidentificador, RUTA_PESOS
from deteccion.consenso_dorsales import ControlDorsales
from interfaz.vista_individual import VistaIndividual
from interfaz.presentacion_individual import agregar_mapa, agregar_panel_caracteristicas, resaltar_jugador
from cancha.referencias import cargar_referencias
from identidad.reconciliacion_pistas import fila_pista
from configuracion import (
    CONFIANZA_TRACKING,
    DURACION_PREDETERMINADA_SEGUNDOS,
    HILOS_OPENCV,
    INTERVALO_OCR_CUADROS,
    INTERVALO_REID_CUADROS,
    INTERVALO_SIGLIP_CUADROS,
    MAX_OCR_POR_TURNO as LIMITE_OCR_TURNO,
    MODELO_SIGLIP,
    RUTA_MODELO_YOLO,
    RUTA_TRACKER,
    SALIDA_PREDETERMINADA,
    SEGUNDO_INICIO_PREDETERMINADO,
    TAMANO_IMAGEN_YOLO,
    VIDEO_PREDETERMINADO,
)

# ==========================================
# CONFIGURACION
# ==========================================

VIDEO = VIDEO_PREDETERMINADO  # La web sustituye el valor por el archivo elegido.
SEGUNDO_INICIO = SEGUNDO_INICIO_PREDETERMINADO  # Inicio histórico usado como fallback.
SALIDA = SALIDA_PREDETERMINADA  # La web sustituye la ruta por la carpeta de la corrida.
MODO_INDIVIDUAL = False  # El modo se decide por solicitud web.
MODO_EQUIPO = False  # Se activa solo al elegir seguimiento del equipo.
MODO_SELECCION = False  # Se deriva de los modos individual/equipo al iniciar.
CAMARA_FIJA = False  # Paneo/cortes son posibles; fija requiere elección explícita.
EXCLUIR_FRANJA_INFERIOR = None  # No se elimina imagen sin conocer una gráfica inferior.
CALIBRACION_INDIVIDUAL = None  # Se usan referencias conocidas salvo archivo indicado.
SELECCION_INDIVIDUAL = None  # El clic inicial establece la identidad.
NOMBRE_JUGADOR = ''  # Nombre vacío conserva el rótulo genérico.
AVANCE_WEB = False  # Solo se activa para emitir cuadros de progreso a la web.
MOSTRAR_CARACTERISTICAS = False  # Panel visual opcional apagado por defecto.
UNIFORMES_AZUL_BLANCO = False  # La calibración es específica del partido de prueba.
USAR_REID = RUTA_PESOS.is_file()  # Evita activar OSNet si faltan sus pesos.
USAR_OCR_DORSALES = False  # OCR grupal apagado por su costo; individual puede activarlo.
USAR_SIGLIP = False  # Modelo remoto pesado opt-in.
USAR_POSE = True  # Pose ayuda a delimitar regiones del jugador individual.
CRUCES_LARGOS = False  # Recuperación extendida solo se habilita por opción.
MOSTRAR_VISTA_PREVIA = False  # Ejecución web headless, sin ventanas bloqueantes.
FILTRAR_PISO_CANCHA = True  # Reduce detecciones fuera de la superficie de juego.
DEBUG_BORDES_CANCHA = True  # Se dibuja para revisar el filtro en el video exportado.
YOLO_IMGSZ = TAMANO_IMAGEN_YOLO  # 640 equilibra detalle y tiempo de inferencia.
INTERVALO_OCR = INTERVALO_OCR_CUADROS  # Cada 30 cuadros limita costo en modo grupal.
MAX_OCR_POR_TURNO = LIMITE_OCR_TURNO  # Dos candidatos acotan latencia por turno.
INTERVALO_SIGLIP = INTERVALO_SIGLIP_CUADROS  # Evita recalcular apariencia cada cuadro.
INTERVALO_REID = INTERVALO_REID_CUADROS  # OSNet cada diez cuadros conserva evidencia reciente.
MODELO_YOLO = str(RUTA_MODELO_YOLO)  # Ultralytics recibe la ruta local como texto.
TRACKER = str(RUTA_TRACKER)  # BoT-SORT configurado para retener detecciones débiles.
SEGUNDOS_PROCESAR = DURACION_PREDETERMINADA_SEGUNDOS  # La web lo reemplaza con duración elegida.

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Evitar competencia entre los pools de OpenCV y PyTorch durante la inferencia.
cv2.setNumThreads(HILOS_OPENCV)

if __name__ == '__main__':
    opciones = parsear_opciones(VIDEO, SEGUNDO_INICIO)
    if opciones.dispositivo == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('Se solicitó GPU, pero PyTorch no detecta CUDA en este equipo.')
    DEVICE = ('cuda' if opciones.dispositivo == 'cuda' or
              (opciones.dispositivo == 'auto' and torch.cuda.is_available()) else 'cpu')
    SEGUNDO_INICIO = opciones.inicio
    VIDEO = opciones.video
    MODO_INDIVIDUAL = opciones.individual
    MODO_EQUIPO = opciones.equipo
    MODO_SELECCION = MODO_INDIVIDUAL or MODO_EQUIPO
    SELECCION_INDIVIDUAL = opciones.seleccion
    NOMBRE_JUGADOR = ' '.join(opciones.nombre_jugador.split())[:40]
    AVANCE_WEB = opciones.avance_web
    MOSTRAR_CARACTERISTICAS = opciones.mostrar_caracteristicas
    UNIFORMES_AZUL_BLANCO = opciones.uniformes_azul_blanco
    CAMARA_FIJA = opciones.camara_fija
    if opciones.excluir_franja_inferior is not None:
        EXCLUIR_FRANJA_INFERIOR = opciones.excluir_franja_inferior / 100
    CALIBRACION_INDIVIDUAL = opciones.calibracion
    CRUCES_LARGOS = opciones.cruces_largos
    if opciones.segundos is not None:
        SEGUNDOS_PROCESAR = opciones.segundos
    elif MODO_SELECCION:
        SEGUNDOS_PROCESAR = 0
    USAR_OCR_DORSALES = (MODO_INDIVIDUAL or USAR_OCR_DORSALES or opciones.verificar_dorsales) and not opciones.sin_ocr
    SALIDA = opciones.salida
    USAR_SIGLIP = opciones.siglip
    USAR_REID = USAR_REID and not opciones.sin_reid and not USAR_SIGLIP
    USAR_POSE = not opciones.sin_pose

# ==========================================
# CARGAR MODELOS
# ==========================================

print("Dispositivo:", DEVICE)
print("Cargando YOLO11s...")

detector = DetectorJugadores(MODELO_YOLO)
posible_jugador = partial(filtrar_jugador, uniformes_azul_blanco=UNIFORMES_AZUL_BLANCO)
dibujar_jugador = partial(rotular_jugador, uniformes_azul_blanco=UNIFORMES_AZUL_BLANCO)

if USAR_SIGLIP:
    from transformers import AutoModel, AutoProcessor
    print("Cargando SigLIP...")
    processor = AutoProcessor.from_pretrained(MODELO_SIGLIP, use_fast=False)
    siglip = AutoModel.from_pretrained(MODELO_SIGLIP).to(DEVICE).eval()
    extraer_caracteristicas = partial(obtener_caracteristicas, processor=processor,
                                      siglip=siglip, dispositivo=DEVICE)
else:
    print('SigLIP desactivado. Apariencia: OSNet ligero + color/textura.' if USAR_REID
          else 'Modo rapido: apariencia por color y textura; SigLIP desactivado.')

print("Modelos cargados correctamente.")


# ==========================================
# FILTRAR PERSONAS
# ==========================================

def contorno_cancha(frame):
    """Delimitar parquet en tomas abiertas; devolver None en otros planos."""
    return obtener_contorno_cancha(frame) if FILTRAR_PISO_CANCHA else None


def procesar_video():

    if Path(VIDEO).resolve() == Path(SALIDA).resolve():
        raise ValueError('La salida debe ser distinta del video original.')
    cap = cv2.VideoCapture(VIDEO)

    if not cap.isOpened():
        print("No se pudo abrir el video.")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        fps = 30

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_inicio = int(fps * SEGUNDO_INICIO)
    total_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_video > 0 and frame_inicio >= total_video:
        print("El segundo de inicio queda fuera del video.")
        cap.release()
        return

    # ======================================
    # APRENDER EQUIPOS
    # ======================================

    uniformes = None if UNIFORMES_AZUL_BLANCO else aprender_uniformes_video(
        cap, frame_inicio, fps, total_video, detector=detector, tamano=YOLO_IMGSZ,
        dispositivo=DEVICE, filtrar_jugador=posible_jugador)
    if uniformes is not None:
        print('Uniformes aprendidos del video.' if uniformes.centros is not None
              else 'Uniformes ambiguos. El seguimiento usará las demás señales.')

    # Aprendizaje y salida comienzan en el segmento solicitado.
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_inicio)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = None if MODO_SELECCION else cv2.VideoWriter(SALIDA, fourcc, fps, (ancho, alto))
    inicio_exportacion = None
    id_seleccionado = None
    equipo_seleccionado = None
    if writer is not None and not writer.isOpened():
        print("No se pudo crear el video.")
        cap.release()
        return

    # ======================================
    # HISTORIALES
    # ======================================

    # El tracker grupal presenta las opciones del clic inicial. Después,
    # la identidad elegida se decide directamente sobre las detecciones.
    seguimiento = SeguimientoJugadores(ventana=10, memoria=max(10, int(fps * 3)), fps=fps)
    individual = None
    if MODO_INDIVIDUAL:
        centros = uniformes.centros if uniformes is not None else None
        individual = SeguimientoIndividual(fps, USAR_REID, CRUCES_LARGOS, centros=centros,
                                          perfiles=uniformes.perfiles if uniformes is not None else None,
                                          uniformes_azul_blanco=UNIFORMES_AZUL_BLANCO)
    pose = PoseIndividual(DEVICE) if MODO_INDIVIDUAL and USAR_POSE else None
    vista_individual = None
    if MODO_SELECCION:
        try:
            referencias = (cargar_referencias(VIDEO, CALIBRACION_INDIVIDUAL)
                           if MODO_INDIVIDUAL else ())
            excluir = EXCLUIR_FRANJA_INFERIOR
            if excluir is None:
                excluir = .15 if referencias and CALIBRACION_INDIVIDUAL is None else 0.
            vista_individual = VistaIndividual(fps, camara_fija=CAMARA_FIJA,
                                              excluir_inferior=excluir, referencias=referencias,
                                              inicio=SEGUNDO_INICIO, video=VIDEO,
                                              procesar_sin_vista=True, seleccion=SELECCION_INDIVIDUAL)
        except (RuntimeError, OSError, ValueError):
            cap.release()
            raise
    movimiento_camara = MovimientoCamara(detectar_cortes=True)
    lector_dorsal = LectorDorsal(gpu=DEVICE == 'cuda', activo=USAR_OCR_DORSALES,
                               usar_parseq=MODO_SELECCION)
    # Distribuir el mismo presupuesto en el tiempo para confirmar antes al elegido.
    intervalo_ocr = max(1, INTERVALO_OCR // MAX_OCR_POR_TURNO) if vista_individual else INTERVALO_OCR
    tope_ocr = 1 if vista_individual else MAX_OCR_POR_TURNO
    control_dorsales = ControlDorsales(max_edad=max(30,int(fps*5)), separacion=max(1,int(fps/10)))
    cache_apariencia = {}
    cache_reid = {}
    pistas_limpias = set()
    reidentificador = Reidentificador(DEVICE) if USAR_REID else None
    print('Reidentificacion OSNet x0.25:', 'activa' if reidentificador else 'desactivada')
    diagnostico = []
    trayectorias = []
    pistas_locales = []
    cancha_estable = None
    carpeta_diagnostico = Path(SALIDA).with_suffix('')
    carpeta_diagnostico.mkdir(parents=True, exist_ok=True)
    carpeta_recortes_jugador = carpeta_diagnostico / 'recortes_jugador'
    if MODO_INDIVIDUAL:
        carpeta_recortes_jugador.mkdir(parents=True, exist_ok=True)

    contador = 0
    mostrar_vista_previa = MOSTRAR_VISTA_PREVIA and not MODO_SELECCION
    ventana_abierta = False
    plano_cercano_anterior = False

    limite = (
        max(1, int(fps * SEGUNDOS_PROCESAR))
        if SEGUNDOS_PROCESAR > 0
        else float("inf")
    )

    print(f"\nProcesando desde {SEGUNDO_INICIO:.1f} s del video original...")
    inicio_procesamiento = perf_counter()
    proxima_previa = inicio_procesamiento
    total_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    disponibles = max(0, total_video - frame_inicio)
    total_objetivo = min(disponibles, int(limite)) if limite != float('inf') else disponibles

    while cap.isOpened() and contador < limite:

        ret, frame = cap.read()

        if not ret:
            break

        # No filtrar detecciones debiles antes de la asociacion del tracker.
        inicio_detector = perf_counter()
        resultados = detector.seguir(frame, confianza=CONFIANZA_TRACKING, tamano=YOLO_IMGSZ, tracker=TRACKER)

        imagen = frame.copy()
        inicio_camara = perf_counter()
        boxes = resultados[0].boxes
        plano_cercano = False
        if boxes is not None and len(boxes):
            coords_plano = boxes.xyxy.cpu().numpy()
            areas = (coords_plano[:, 2] - coords_plano[:, 0]) * (coords_plano[:, 3] - coords_plano[:, 1])
            alturas = coords_plano[:, 3] - coords_plano[:, 1]
            plano_cercano = bool(np.any((areas > ancho * alto * .18) & (alturas > alto * .65)))
        cambio_plano = plano_cercano != plano_cercano_anterior
        if cambio_plano:
            movimiento_camara = MovimientoCamara(detectar_cortes=True)
        matriz_camara = movimiento_camara.actualizar(frame)
        corte_camara = movimiento_camara.corte
        if cambio_plano or corte_camara:
            seguimiento.cambio_de_plano()
            cancha_estable = None
            if vista_individual:
                vista_individual.proyeccion.invalidar()
        plano_cercano_anterior = plano_cercano
        cancha = None if plano_cercano else contorno_cancha(frame)
        if cancha is not None and not plano_cercano:
            propuesta = cancha.reshape(4, 2).astype(np.float32)
            if cancha_estable is None:
                cancha_estable = propuesta
            else:
                # Ignorar saltos incompatibles con el movimiento normal de cámara;
                # en los demás casos amortiguar el ruido frame a frame.
                salto = float(np.mean(np.linalg.norm(propuesta - cancha_estable, axis=1)))
                if salto < ancho * .08:
                    cancha_estable = .82 * cancha_estable + .18 * propuesta
            cancha = cancha_estable.reshape(-1, 1, 2)
        elif plano_cercano:
            cancha = None
        if DEBUG_BORDES_CANCHA and not vista_individual and cancha is not None and len(cancha) >= 3:
            cancha_dibujo = np.round(cancha).astype(np.int32)
            cv2.polylines(
                imagen,
                [cancha_dibujo],
                isClosed=True,
                color=(0, 255, 0),
                thickness=3,
                lineType=cv2.LINE_AA
            )
        if cambio_plano or corte_camara:
            cache_reid.clear()
            cache_apariencia.clear()
            for raw in pistas_limpias:
                control_dorsales.descartar(raw)
            pistas_limpias.clear()
        if individual is not None:
            individual.preparar_cuadro(None if CAMARA_FIJA else matriz_camara, cambio_plano or corte_camara)
        activo_individual = individual is not None and individual.id is not None
        if not plano_cercano and not activo_individual:
            seguimiento.compensar_camara(matriz_camara)
        inicio_apariencia = perf_counter()
        boxes = resultados[0].boxes

        cantidad_yolo = (
            0 if boxes is None else len(boxes)
        )

        cantidad_clasificados = 0
        cantidad_bloqueados = 0

        detecciones = []
        recuadros_pendientes = []
        duplicados_descartados = 0
        ids_ocr = set()
        rechazos_cancha = []
        franja_cancha = {}
        if plano_cercano or boxes is None or len(boxes) == 0:
            for raw in pistas_limpias:
                cache_reid.pop(raw, None)
                cache_apariencia.pop(raw, None)
                control_dorsales.descartar(raw)
            pistas_limpias.clear()
        if plano_cercano and boxes is not None:
            recuadros_pendientes = list(zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()))
        if boxes is not None and not plano_cercano:
            pendientes = []
            ids_raw = (boxes.id.int().cpu().tolist() if boxes.id is not None
                       else [-(i + 1) for i in range(len(boxes))])
            coordenadas = boxes.xyxy.cpu().numpy()
            confianzas = boxes.conf.cpu().numpy()
            equipos_nms = None
            if UNIFORMES_AZUL_BLANCO:
                camisetas_nms = [recortar_camiseta(frame, box) for box in coordenadas]
                equipos_nms = [clasificar_uniforme_azul_blanco(c) if c is not None else None
                               for c in camisetas_nms]
            elif uniformes.centros is not None:
                clasificaciones = [uniformes.clasificar(recortar_camiseta(frame, box))
                                    for box in coordenadas]
                equipos_nms = [equipo if fuerte else None for equipo, fuerte in clasificaciones]
            conservar = seguimiento.indices_sin_duplicados(coordenadas, confianzas, equipos_nms)
            duplicados_descartados = len(coordenadas) - len(conservar)
            coordenadas, confianzas = coordenadas[conservar], confianzas[conservar]
            ids_raw = [ids_raw[i] for i in conservar]
            lados = np.maximum(0, np.minimum(coordenadas[:,None,2:], coordenadas[None,:,2:]) -
                               np.maximum(coordenadas[:,None,:2], coordenadas[None,:,:2]))
            intersecciones = np.prod(lados, axis=2)
            areas = np.prod(coordenadas[:,2:] - coordenadas[:,:2], axis=1)
            solapes = intersecciones / np.maximum(areas[:,None] + areas[None,:] - intersecciones, 1e-8)
            np.fill_diagonal(solapes, 0)
            # IoU puede ser bajo si una caja pequeña queda dentro de otra.
            contenciones = intersecciones / np.maximum(np.minimum(areas[:, None], areas[None, :]), 1e-8)
            np.fill_diagonal(contenciones, 0)
            for indice, (box, raw_id, confianza) in enumerate(zip(
                coordenadas, ids_raw,
                confianzas
            )):
                conocido = (individual.coincide_local(raw_id, box, contador) if activo_individual
                            else seguimiento.conocido(raw_id, box, contador))
                if not conocido:
                    motivo = motivo_rechazo_cancha(box, frame, cancha,
                                                  uniformes_azul_blanco=UNIFORMES_AZUL_BLANCO)
                    if motivo is not None:
                        # La franja no amplía la cancha para detecciones grupales.
                        if activo_individual and cancha is not None and motivo in ('contorno', 'piso'):
                            distancia = distancia_al_contorno(box, cancha)
                            if raw_id >= 0 and confianza >= .25 and abs(distancia) <= .025 * ancho:
                                franja_cancha[raw_id] = (motivo, distancia)
                            else:
                                rechazos_cancha.append(f'{raw_id}={motivo}({distancia:+.0f}px)')
                                continue
                        else:
                            if MODO_INDIVIDUAL:
                                rechazos_cancha.append(f'{raw_id}={motivo}')
                            continue
                camiseta = recortar_camiseta(frame, box)
                if camiseta is None:
                    recuadros_pendientes.append((box, float(confianza)))
                    continue
                histograma = obtener_histograma_hsv(camiseta)
                regiones = recortes_persona(frame, box, incluir_inferior=MODO_INDIVIDUAL)
                solape = float(solapes[indice].max(initial=0.))
                contencion = float(contenciones[indice].max(initial=0.))
                pendientes.append((box, raw_id, float(confianza), camiseta, histograma, regiones,
                                   solape > .20, solape, contencion))

            # Un ID local puede cambiar de dueño al salir de un cruce.
            # Invalidar sus descriptores y lecturas en todos los modos.
            limpios = {r[1] for r in pendientes if r[1] >= 0 and r[7] <= SOLAPE_LIMPIO and r[8] <= .30}
            for raw in pistas_limpias ^ limpios:
                cache_reid.pop(raw, None)
                cache_apariencia.pop(raw, None)
                control_dorsales.descartar(raw)
            pistas_limpias = limpios
            refrescar_individual = activo_individual and individual.buscar_reid(pendientes, contador)
            intervalo_reid = max(3, round(.17 * fps)) if activo_individual else INTERVALO_REID
            if activo_individual and individual.confianza.contradicciones:
                intervalo_reid = 1  # Verificar la siguiente vista sin reutilizar el embedding anterior.
            if reidentificador is not None:
                if vista_individual:
                    for p in pendientes:
                        if p[6]:
                            cache_reid.pop(p[1], None)
                refrescar_reid = [
                    p for p in pendientes if not p[6] and 'cuerpo' in p[5]
                    and p[1] in pistas_limpias
                    and (not activo_individual or refrescar_individual or p[1] == individual.ultimo_raw)
                    and (p[1] not in cache_reid or contador - cache_reid[p[1]][0] >= intervalo_reid
                         or (refrescar_individual and p[2] >= .25))]
                for inicio in range(0, len(refrescar_reid), 8):
                    lote_reid = refrescar_reid[inicio:inicio + 8]
                    embeddings = reidentificador.extraer([p[5]['cuerpo'] for p in lote_reid])
                    for registro, embedding in zip(lote_reid, embeddings):
                        cache_reid[registro[1]] = (contador, embedding)

            # Redes costosas solo para IDs nuevos o cada 15 frames.
            refrescar = [p for p in pendientes if USAR_SIGLIP and (p[1] not in pistas_limpias or p[1] not in cache_apariencia
                         or contador - cache_apariencia[p[1]][0] >= INTERVALO_SIGLIP)]
            for inicio in range(0, len(refrescar), 8):
                lote_nuevo = refrescar[inicio:inicio + 8]
                nuevos = extraer_caracteristicas([p[3] for p in lote_nuevo])
                for registro, vector in zip(lote_nuevo, nuevos):
                    cache_apariencia[registro[1]] = (contador, vector)
            turno_ocr = max(1, round(.13 * fps)) if activo_individual else intervalo_ocr
            hacer_ocr = lector_dorsal.disponible and contador % turno_ocr == 0
            candidatos_ocr = []
            recortes_ocr = {}
            # Posicion, color y regiones baratas se actualizan en TODOS los frames.
            for inicio in range(0, len(pendientes), 8):
                lote = pendientes[inicio:inicio + 8]
                for registro in lote:
                    box, raw_id, confianza, camiseta, histograma, regiones, ocluido, solape, contencion = registro
                    partes = {nombre: descriptor_rapido(recorte)
                              for nombre, recorte in regiones.items() if nombre != 'dorsal'}
                    if USAR_SIGLIP:
                        _, vector = cache_apariencia[raw_id]
                    else:
                        # Mismo descriptor y dimension durante toda la ejecucion.
                        vector = descriptor_rapido(np.asarray(camiseta)[:, :, ::-1].copy())
                    color_uniforme = color_central(np.asarray(camiseta)) if individual is not None else None
                    if UNIFORMES_AZUL_BLANCO:
                        equipo_torso = clasificar_uniforme_azul_blanco(camiseta)
                        equipo, equipo_fuerte = clasificar_uniforme_azul_blanco(
                            camiseta, devolver_confianza=True, shorts=regiones.get('shorts'))
                        uniforme_contradictorio = equipo_torso in (0, 1) and equipo is None
                        sim_siglip, sim_hsv = 0.0, 0.0
                    else:
                        equipo, equipo_fuerte = (uniformes.clasificar_color(color_uniforme) if individual is not None
                                                else uniformes.clasificar(camiseta))
                        uniforme_contradictorio = False
                        sim_siglip, sim_hsv = 0., 0.
                    deteccion = {
                        'box': box.copy(), 'raw_id': raw_id,
                        'confianza': confianza, 'vector': vector.copy(),
                        'histograma': histograma.copy(), 'equipo': equipo,
                        'partes': partes, 'dorsal': None,
                        'dorsal_lectura': None, 'dorsal_verificado': False,
                        'equipo_fuerte': equipo_fuerte,
                        'color_uniforme': color_uniforme,
                        'uniforme_contradictorio': uniforme_contradictorio,
                        'reid': cache_reid.get(raw_id, (None, None))[1],
                        'reid_frame': cache_reid.get(raw_id, (None, None))[0],
                        'ocluido': ocluido,
                        'solape': solape,
                        'contencion': contencion,
                        'sim_siglip': sim_siglip or 0.0,
                        'sim_hsv': sim_hsv or 0.0,
                    }
                    if individual is not None and individual.limpia(deteccion):
                        deteccion['perfil_torso'] = perfil_central(np.asarray(camiseta))
                        deteccion['arbitro'] = uniforme_arbitral(regiones.get('cuerpo'))
                    if raw_id in franja_cancha:
                        motivo, distancia = franja_cancha[raw_id]
                        if (individual.equipo not in (0, 1) or equipo != individual.equipo
                                or not individual.limpia(deteccion) or deteccion.get('arbitro')):
                            rechazos_cancha.append(f'{raw_id}=franja_sin_respaldo({motivo},{distancia:+.0f}px)')
                            continue
                    detecciones.append(deteccion)
                    if (hacer_ocr and raw_id >= 0 and raw_id not in recortes_ocr
                            and not ocluido and 'dorsal' in regiones
                            and raw_id in pistas_limpias
                            and (individual.equipo_compatible(deteccion) if activo_individual
                                 else equipo in (0, 1) and equipo_fuerte)):
                        candidatos_ocr.append(deteccion)
                        recortes_ocr[raw_id] = regiones['dorsal']

            if activo_individual and pose is not None and pose.modelo is not None:
                seleccion_pose = pose.candidatos(individual, detecciones, contador, hacer_ocr)
                pose.extraer(frame, detecciones, seleccion_pose)
                for d in seleccion_pose:
                    raw = d['raw_id']
                    if (hacer_ocr and 'torso_pose' in d and raw in pistas_limpias
                            and raw not in recortes_ocr and individual.equipo_compatible(d)):
                        candidatos_ocr.append(d)
                        recortes_ocr[raw] = d['torso_pose']
            enfoque = (individual.prioridad_ocr if activo_individual else
                       seguimiento.prioridad_dorsal if MODO_SELECCION else None)
            presupuesto_ocr = 2 if activo_individual and contador > individual.ultimo_frame + 1 else tope_ocr
            for candidato in control_dorsales.elegir(candidatos_ocr, contador, presupuesto_ocr, enfoque):
                raw = candidato['raw_id']
                if activo_individual:
                    perfil = individual.torso.perfiles.get(individual.equipo)
                    lectura = lector_dorsal.leer_individual(recortes_ocr[raw], perfil)
                else:
                    lectura = lector_dorsal.leer(recortes_ocr[raw])
                if lectura is None and 'torso_pose' in candidato and candidato['torso_pose'] is not recortes_ocr[raw]:
                    lectura = lector_dorsal.leer(candidato['torso_pose'])
                candidato['dorsal_lectura'] = lectura
                control_dorsales.registrar(raw, lectura, contador)
                ids_ocr.add(raw)
            for deteccion in detecciones:
                if deteccion['ocluido'] or deteccion['raw_id'] not in pistas_limpias:
                    continue
                dorsal = control_dorsales.confirmado(deteccion['raw_id'], contador,
                                                     reciente=control_dorsales.separacion)
                deteccion['dorsal'] = dorsal
                deteccion['dorsal_verificado'] = dorsal is not None
                deteccion['dorsal_repetido'] = control_dorsales.consenso(
                    deteccion['raw_id'], contador, 2, reciente=max(3, round(.5 * fps)))

        inicio_asociacion = perf_counter()
        if MODO_INDIVIDUAL:
            pistas_locales.extend(fila_pista(contador, d['box'], d['raw_id'], d['confianza'],
                                            d['equipo'] if d['equipo_fuerte'] else None,
                                            d['ocluido'], d['dorsal_lectura']) for d in detecciones
                                  if d['raw_id'] >= 0)
        if vista_individual:
            cajas = boxes.xyxy.cpu().numpy() if boxes is not None else []
        if activo_individual:
            vista_individual.preparar_plano(frame, cajas, plano_cercano)
            calibracion = vista_individual.calibracion_actual
            if calibracion is not None and individual.punto_cancha is not None:
                for d in detecciones:
                    if individual.limpia(d):
                        d['punto_cancha'] = vista_individual.proyeccion.proyectar(
                            d['box'], frame.shape, calibracion)
            observado = individual.actualizar(detecciones, contador, frame.shape[:2])
            visibles = [observado] if observado is not None else []
            predicciones = []
        else:
            visibles = seguimiento.actualizar(detecciones, contador, permitir_seleccion=(
                MODO_SELECCION and inicio_exportacion is None))
            predicciones = ([] if plano_cercano else
                            seguimiento.predecir(contador, ancho, alto, visibles))
        fin_asociacion = perf_counter()
        if contador % 300 == 0:
            control_dorsales.limpiar(contador)
            cache_apariencia = {k: v for k, v in cache_apariencia.items()
                                if contador - v[0] <= max(300, fps * 15)}
            cache_reid = {k: v for k, v in cache_reid.items() if contador - v[0] <= max(300, fps * 15)}
        cantidad_clasificados = len(visibles)
        cantidad_bloqueados = 1 if activo_individual else sum(t['id'] is not None for t in seguimiento.tracks)
        recuperaciones = individual.recuperaciones if individual is not None else seguimiento.recuperaciones
        diagnostico.append({
            'frame': contador, 'segundo_video': SEGUNDO_INICIO + contador / fps,
            'yolo': cantidad_yolo, 'aptas_para_tracking': len(detecciones),
            'confirmados_visibles': cantidad_clasificados,
            'ids_reservados': cantidad_bloqueados,
            'recuperaciones': recuperaciones,
            'camara_compensada': matriz_camara is not None,
            'cambio_de_plano': bool(cambio_plano or movimiento_camara.corte),
            'primer_plano': plano_cercano, 'predicciones': len(predicciones),
            'duplicados_descartados': duplicados_descartados,
            'rechazos_cancha': ','.join(rechazos_cancha),
            'candidatos_franja_cancha': ','.join(
                f"{d['raw_id']}={franja_cancha[d['raw_id']][1]:+.0f}px"
                for d in detecciones if d['raw_id'] in franja_cancha),
            'intentos_ocr': len(ids_ocr),
            'lecturas_ocr': sum(d['dorsal_lectura'] is not None for d in detecciones),
            'ids_con_dorsal': (int(individual.dorsal is not None) if activo_individual else
                               sum(seguimiento.dorsal_confirmado(t) is not None
                                   for t in seguimiento.tracks if t['id'] is not None)),
            'ms_detector': (inicio_camara - inicio_detector) * 1000,
            'ms_camara': (inicio_apariencia - inicio_camara) * 1000,
            'ms_apariencia_ocr': (inicio_asociacion - inicio_apariencia) * 1000,
            'ms_asociacion': (fin_asociacion - inicio_asociacion) * 1000,
        })
        # No ocultar detecciones por no tener todavia una identidad confirmada.
        raw_confirmados = {j['raw_id'] for j in visibles}
        recuadros_pendientes.extend((d['box'], d['confianza']) for d in detecciones
                                    if d['raw_id'] not in raw_confirmados)
        for box, confianza in ([] if vista_individual else recuadros_pendientes):
            dibujar_jugador(imagen, box, None, None, confianza, 0.0, 0.0,
                            estado='Primer plano' if plano_cercano else None)
        for jugador in predicciones:
            if MODO_INDIVIDUAL and jugador['jugador_id'] != id_seleccionado:
                continue
            if MODO_EQUIPO and jugador['equipo'] != equipo_seleccionado:
                continue
            dibujar_jugador(imagen, jugador['box'], jugador['jugador_id'], jugador['equipo'],
                            0.0, 0.0, 0.0, dorsal=jugador['dorsal'],
                            estado=f"Predicho {jugador['frames_predichos']}f")
        if vista_individual:
            try:
                continuar = vista_individual.presentar(frame, cajas, visibles, plano_cercano,
                                                        seguimiento.seleccionables_pendientes(),
                                                        seguimiento.confirmar_pendiente, preparado=activo_individual)
            except RuntimeError:
                cap.release()
                if writer is not None:
                    writer.release()
                vista_individual.cerrar()
                raise
            if not continuar:
                break
            id_seleccionado = getattr(vista_individual, 'pista', None)
            if writer is None and id_seleccionado is not None:
                writer = cv2.VideoWriter(SALIDA, fourcc, fps, (ancho, alto))
                if not writer.isOpened():
                    writer.release()
                    cap.release()
                    vista_individual.cerrar()
                    print("No se pudo crear el video.")
                    return
                inicio_exportacion = contador
                print(f"Jugador {id_seleccionado} seleccionado. Procesando hasta el final del tramo...")
            promocionado = getattr(vista_individual, 'confirmado_manual', None)
            if promocionado is not None:
                visibles.append(promocionado)
                diagnostico[-1]['confirmados_visibles'] += 1
                diagnostico[-1]['ids_reservados'] = sum(t['id'] is not None for t in seguimiento.tracks)
            if individual is not None and id_seleccionado is not None and individual.id is None:
                elegido = vista_individual.seleccionado()
                if elegido is not None:
                    original = next((d for d in detecciones if d['raw_id'] == elegido['raw_id']), elegido)
                    if pose is not None:
                        pose.extraer(frame, detecciones, [original])
                    observado = individual.seleccionar(elegido, original, contador, frame.shape[:2])
                    visibles = vista_individual.visibles = [observado]
                    diagnostico[-1]['confirmados_visibles'] = 1
                    diagnostico[-1]['ids_reservados'] = 1
            if MODO_EQUIPO and equipo_seleccionado is None and id_seleccionado is not None:
                elegido = next((j for j in visibles if j['jugador_id'] == id_seleccionado), None)
                if elegido is None:
                    elegido = next((t for t in seguimiento.tracks if t['id'] == id_seleccionado), None)
                equipo = elegido.get('equipo') if elegido is not None else None
                if equipo in (0, 1):
                    equipo_seleccionado = equipo
                    print(f"Equipo {('A' if equipo == 0 else 'B')} seleccionado. Siguiendo a todos sus jugadores...")
        for jugador in visibles:
            if MODO_INDIVIDUAL and jugador['jugador_id'] != id_seleccionado:
                continue
            if MODO_EQUIPO and equipo_seleccionado is not None and jugador['equipo'] != equipo_seleccionado:
                continue
            if MODO_INDIVIDUAL:
                # Guardar cada observación aceptada inmediatamente. `visibles` no
                # incluye las cajas estimadas durante una pérdida de seguimiento.
                x1, y1, x2, y2 = map(int, map(round, jugador['box']))
                x1, x2 = max(0, x1), min(ancho, x2)
                y1, y2 = max(0, y1), min(alto, y2)
                if x2 > x1 and y2 > y1:
                    recorte = frame[y1:y2, x1:x2]
                    ruta_recorte = carpeta_recortes_jugador / f'frame_{contador:06d}.jpg'
                    if not cv2.imwrite(str(ruta_recorte), recorte):
                        raise RuntimeError(f'No se pudo guardar el recorte del frame {contador}.')
            trayectorias.append({
                'frame': contador, 'segundo_video': SEGUNDO_INICIO + contador / fps,
                'id': jugador['jugador_id'], 'id_bytetrack': jugador['raw_id'],
                'confianza': jugador['confianza'],
                'solape_parcial': jugador.get('ocluido', False),
                'equipo_bloqueado': jugador['equipo'],
                'dorsal_consenso': jugador.get('dorsal') or '',
                'dorsal_lectura': jugador.get('dorsal_lectura') or '',
                'dorsal_verificado': jugador.get('dorsal_verificado',False),
                'equipo_observado': next((d['equipo'] for d in detecciones
                                          if d['raw_id'] == jugador['raw_id']), None),
                'x1': float(jugador['box'][0]), 'y1': float(jugador['box'][1]),
                'x2': float(jugador['box'][2]), 'y2': float(jugador['box'][3]),
            })
            if MODO_INDIVIDUAL:
                continue
            dibujar_jugador(
                imagen, jugador['box'], jugador['jugador_id'], jugador['equipo'],
                jugador['confianza'], jugador['sim_siglip'], jugador['sim_hsv'],
                dorsal=jugador['dorsal']
            )

        if contador % 30 == 0:
            print(
                f"Frame {contador} | Video: {SEGUNDO_INICIO + contador / fps:.1f}s "
                f"| YOLO: {cantidad_yolo} | IDs asociados: {cantidad_clasificados} "
                f"| Sin confirmar: {len(recuadros_pendientes)} | IDs reservados: {cantidad_bloqueados}"
                f" | Recuperados: {recuperaciones}"
                f" | Predichos: {len(predicciones)} | Primer plano: {plano_cercano}"
                f" | Duplicados descartados: {duplicados_descartados} | OCR: {len(ids_ocr)} intentos"
            )


        # ==================================
        # GUARDAR Y MOSTRAR VIDEO
        # ==================================

        jugador = None
        if individual is not None:
            punto = vista_individual.registrar(contador, cambio_de_plano=diagnostico[-1]['cambio_de_plano'],
                                               mostrar_ultima_posicion=False)
            if individual.ultimo_frame == contador:
                individual.punto_cancha = punto
            jugador = vista_individual.jugador_para_video()
            # La predicción se añade sólo al render, después del registro analítico.
            estimacion = (individual.caja_estimada(contador, frame.shape[:2])
                          if jugador is None and not plano_cercano else None)
            identidad = individual.confianza
            mediana_visual, mediana_osnet = identidad.medianas()
            lider = individual.candidato
            evidencia = individual.evidencia
            estado_vista = 'Posición estimada' if estimacion is not None else ESTADOS[individual.estado]
            if jugador is None and lider is not None and lider.votos:
                estado_vista += f" · {lider.votos} votos a favor"
            elif jugador is not None or estimacion is not None:
                estado_vista += f" · {identidad.nivel.replace('_', ' ')} ({identidad.valor}/100)"
            elif individual.id is not None and individual.estado == 'buscando':
                estado_vista = 'Buscando al jugador · sin coincidencia suficiente'
            diagnostico[-1].update(estado_individual=individual.estado, fuente_individual=individual.fuente,
                                  confianza_identidad=identidad.valor, nivel_confianza=identidad.nivel,
                                  contradicciones=identidad.contradicciones,
                                  mediana_visual=mediana_visual, mediana_osnet=mediana_osnet,
                                  prediccion_individual=estimacion is not None,
                                  candidato_local=lider.raw if lider else evidencia.get('raw'),
                                  pista_original=evidencia.get('original'),
                                  error_original=evidencia.get('error_original'),
                                  original_limpia=evidencia.get('original_limpia'),
                                  original_protegida=evidencia.get('protegida'),
                                  segundo_candidato=evidencia.get('segundo'),
                                  descartados_por_dorsal=','.join(evidencia.get('descartados', [])),
                                  torso_original=evidencia.get('torso_original'),
                                  torso_aislado=bool(evidencia.get('torso_aislado')),
                                  minimo_osnet_equipo=evidencia.get('minimo_equipo'),
                                  peso_inferior_extra=evidencia.get('peso_inferior'),
                                  fuente_torso=evidencia.get('fuente_torso'),
                                  descartados_por_torso=','.join(evidencia.get('rivales', [])),
                                  pistas_liberadas=','.join(evidencia.get('liberadas', [])),
                                  rechazos_transferencia=','.join(evidencia.get('rechazos', [])),
                                  dorsal_inicial=individual.dorsal_inicial,
                                  dorsal_reserva=individual.dorsal_reserva,
                                  ocr_aislado=evidencia.get('ocr_aislado'),
                                  votos_candidato=lider.votos if lider else evidencia.get('votos'),
                                  votos_requeridos=evidencia.get('requeridos'),
                                  votos_id_actual=evidencia.get('votos_propios'),
                                  osnet_ponderado=evidencia.get('reid_ponderado'),
                                  comparaciones_giro=','.join(evidencia.get('comparaciones_giro', [])),
                                  respaldo_giro=evidencia.get('respaldo_giro', False),
                                  evaluaciones_candidato=evidencia.get('evaluaciones'),
                                  proporcion_minima=evidencia.get('proporcion'),
                                  distancia_kalman=evidencia.get('distancia'),
                                  similitud_visual=evidencia.get('apariencia'),
                                  similitud_osnet=evidencia.get('osnet'),
                                  pose_activa=pose is not None and pose.modelo is not None,
                                  regiones_pose=evidencia.get('regiones_pose'),
                                  partes_pose_comparadas=evidencia.get('partes_pose'),
                                  voto_actual=evidencia.get('voto'),
                                  votos_borde=evidencia.get('votos_borde'),
                                  entrada_hacia_dentro=evidencia.get('hacia_dentro'),
                                  margen_candidato=individual.margen,
                                  pistas_ajenas=len(individual.otros),
                                  dorsal_elegido=individual.dorsal,
                                  identidad_en_pausa=individual.id is not None and jugador is None)
            imagen = resaltar_jugador(frame, jugador, NOMBRE_JUGADOR, estado=ESTADOS[individual.estado],
                                      estimacion=estimacion)
            if vista_individual.id is not None:
                agregar_mapa(imagen, vista_individual.recorrido.lienzo)
            if MOSTRAR_CARACTERISTICAS:
                agregar_panel_caracteristicas(imagen, individual, NOMBRE_JUGADOR,
                                              estado_vista, jugador is not None)
        if writer is not None:
            if contador % max(1, int(fps * 3)) == 0:
                cv2.imwrite(str(carpeta_diagnostico / f'frame_{contador:06d}.jpg'), imagen)
            writer.write(imagen)
            if AVANCE_WEB and (perf_counter() >= proxima_previa or contador + 1 == total_objetivo):
                escala = min(1., 840 / ancho)
                previa = cv2.resize(imagen, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
                ok, jpeg = cv2.imencode('.jpg', previa, [cv2.IMWRITE_JPEG_QUALITY, 72])
                if ok:
                    estado = 'Sin identificar'
                    if individual is not None:
                        estado = estado_vista
                    elif MODO_EQUIPO:
                        estado = f"Equipo {'A' if equipo_seleccionado == 0 else 'B'}" if equipo_seleccionado is not None else 'Seleccioná un jugador del equipo'
                    elif not MODO_INDIVIDUAL:
                        estado = 'Todos los jugadores'
                    avance = dict(frame=contador, total=total_objetivo,
                                  segundo=frame_inicio / fps + contador / fps, estado=estado,
                                  jpeg=base64.b64encode(jpeg).decode('ascii'))
                    if individual is not None and MOSTRAR_CARACTERISTICAS:
                        dorsal = individual.dorsal or individual.dorsal_inicial
                        color_lab = (np.round(individual.color_uniforme, 1).astype(float).tolist()
                                     if individual.color_uniforme is not None else None)
                        avance['jugador'] = {
                            'nombre': NOMBRE_JUGADOR,
                            'id_logico': int(individual.id) if individual.id is not None else None,
                            'id_tracker': int(individual.ultimo_raw) if jugador is not None
                                          and individual.ultimo_raw is not None else None,
                            'equipo': ('A' if individual.equipo == 0 else
                                       'B' if individual.equipo == 1 else None),
                            'dorsal': str(dorsal) if dorsal is not None else None,
                            'dorsal_confirmado': individual.dorsal is not None,
                            'color_lab': color_lab,
                            'referencia_apariencia': individual.ancla is not None,
                            'confianza': int(individual.confianza.valor),
                            'estado': estado,
                        }
                    print('AVANCE_WEB ' + json.dumps(avance, ensure_ascii=False), flush=True)
                proxima_previa = perf_counter() + .55
        contador += 1

        if contador % 100 == 0:
            transcurrido = perf_counter() - inicio_procesamiento
            velocidad = contador / max(transcurrido, .001)
            faltantes = max(0, total_objetivo - contador)
            print(
                f"Frames procesados: {contador} "
                f"/ {total_objetivo} | {velocidad:.2f} frames/s "
                f"| Restante aprox: {faltantes / max(velocidad, .001) / 60:.1f} min"
            )

        if mostrar_vista_previa:
            escala = min(1.0, 1000 / ancho)
            vista = cv2.resize(imagen, None, fx=escala, fy=escala)
            try:
                cv2.imshow("Tracking de jugadores", vista)
                ventana_abierta = True
                # Q solo se consulta cuando la vista previa esta disponible.
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            except cv2.error as error:
                print("Vista previa no disponible; se continua guardando el video:", error)
                mostrar_vista_previa = False

    cap.release()
    if vista_individual:
        vista_individual.cerrar()
    if writer is None:
        print("No se eligio un jugador/equipo. No se exporto un video.")
        return
    writer.release()
    if MODO_INDIVIDUAL and vista_individual:
        cv2.imwrite(str(carpeta_diagnostico / 'recorrido_individual.png'),
                    vista_individual.recorrido.lienzo)
        vista_individual.recorrido.exportar(carpeta_diagnostico, contador - inicio_exportacion)
    if contador > 0:
        cv2.imwrite(str(carpeta_diagnostico / 'ultimo_frame.jpg'), imagen)
    guardar_diagnostico(carpeta_diagnostico, diagnostico, trayectorias, uniformes, pistas_locales)
    if ventana_abierta:
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass

    print("\nProcesamiento finalizado.")
    print("Video generado:", SALIDA)


# ==========================================
# INICIAR PROGRAMA
# ==========================================

if __name__ == "__main__":
    procesar_video()
