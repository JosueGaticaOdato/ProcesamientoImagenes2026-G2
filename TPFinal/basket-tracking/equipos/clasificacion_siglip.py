"""Implementa descriptores SigLIP y agrupamiento alternativo de equipos. Usa PyTorch y Transformers para el modelo, OpenCV y NumPy para imagenes y, opcionalmente, UMAP y K-means."""
from pathlib import Path

import cv2
import numpy as np
import torch

from cancha.deteccion_piso import obtener_contorno_cancha
from deteccion.regiones_apariencia import recortar_camiseta
from configuracion import (
    CONFIANZA_APRENDIZAJE_UNIFORME as CONFIANZA,
    FACTOR_DISTANCIA_SIGLIP as FACTOR_DISTANCIA,
    HSV_BINS,
    MARGEN_HSV,
    MARGEN_SIGLIP,
    MAX_MUESTRAS_UNIFORMES as MAX_MUESTRAS,
    SEGUNDOS_APRENDIZAJE_UNIFORMES as SEGUNDOS_APRENDIZAJE,
    SIMILITUD_HSV_MINIMA,
    SIMILITUD_SIGLIP_MINIMA as SIMILITUD_MINIMA,
    UMAP_COMPONENTES,
    UMAP_DISTANCIA_MINIMA as UMAP_DISTANCIA,
    UMAP_VECINOS,
)


def obtener_histograma_hsv(camiseta):
    """
    Obtiene la distribucion de colores
    de la camiseta en formato HSV.
    """

    if camiseta is None:
        return None

    rgb = np.array(camiseta)

    hsv = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2HSV
    )

    histograma = cv2.calcHist(
        [hsv],
        [0, 1],
        None,
        list(HSV_BINS),
        [0, 180, 0, 256]
    )

    histograma = histograma.astype(np.float32)

    # Normalizar para que sume 1
    histograma /= max(
        float(np.sum(histograma)),
        1e-8
    )

    return histograma.flatten()

def obtener_caracteristicas(imagenes, *, processor, siglip, dispositivo):
    """
    Convierte camisetas en vectores SigLIP
    para comparar su similitud visual.
    """

    if not imagenes:
        return np.empty((0, 0), dtype=np.float32)

    entradas = processor(
        images=imagenes,
        return_tensors="pt"
    )

    pixeles = entradas["pixel_values"].to(dispositivo)

    with torch.inference_mode():

        salida = siglip.get_image_features(
            pixel_values=pixeles
        )

        if hasattr(salida, "pooler_output"):
            vectores = salida.pooler_output
        elif isinstance(salida, tuple):
            vectores = salida[0]
        else:
            vectores = salida

        vectores = torch.nn.functional.normalize(
            vectores,
            dim=-1
        )

    return vectores.cpu().numpy().astype(np.float32)

def aprender_equipos(cap, fps, *, video, segundo_inicio, detector, tamano,
                    modelo_siglip, filtrar_piso, filtrar_jugador, extraer_caracteristicas):
    """
    Aprende uniformes usando:
    SigLIP + UMAP + K-means + HSV.
    """

    print("\nAprendiendo uniformes...")

    archivo_video = Path(video)
    datos_video = archivo_video.stat()
    firma = repr((str(archivo_video.resolve()), datos_video.st_size,
                  datos_video.st_mtime_ns, float(segundo_inicio), SEGUNDOS_APRENDIZAJE,
                  MAX_MUESTRAS, tamano, modelo_siglip, filtrar_piso, 'v1'))
    archivo_cache = Path(__file__).resolve().parents[1] / 'uniformes_cache.npz'
    if archivo_cache.exists():
        try:
            with np.load(archivo_cache, allow_pickle=False) as cache:
                if str(cache['firma'].item()) == firma:
                    print('Uniformes recuperados del cache; se omite el aprendizaje.')
                    return (None, None, None, cache['centros'].copy(), None,
                            cache['histogramas'].copy(), cache['otro'].copy())
        except (OSError, ValueError, KeyError):
            print('Cache de uniformes invalido; se vuelve a aprender.')

    camisetas = []
    histogramas = []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    inicio = int(fps * segundo_inicio)
    limite = inicio + int(fps * SEGUNDOS_APRENDIZAJE)

    if total > 0:
        limite = min(limite, total)

    salto = max(1, int(fps / 2))

    for numero in range(inicio, limite, salto):

        cap.set(cv2.CAP_PROP_POS_FRAMES, numero)

        ret, frame = cap.read()

        if not ret:
            break

        # En primeros planos el parquet/paneles ocupan casi todo el cuadro y
        # no representan el perímetro. No intentar delimitar cancha allí.
        cancha = obtener_contorno_cancha(frame) if filtrar_piso else None
        resultados = detector.detectar(
            frame,
            conf=CONFIANZA,
            verbose=False,
            imgsz=tamano
        )

        boxes = resultados[0].boxes

        if boxes is None:
            continue

        for box in boxes.xyxy.cpu().numpy():

            if not filtrar_jugador(box, frame, cancha):
                continue

            camiseta = recortar_camiseta(frame, box)

            if camiseta is None:
                continue

            histograma = obtener_histograma_hsv(
                camiseta
            )

            if histograma is None:
                continue

            camisetas.append(camiseta)
            histogramas.append(histograma)

            if len(camisetas) >= MAX_MUESTRAS:
                break

        if len(camisetas) >= MAX_MUESTRAS:
            break

    print("Camisetas encontradas:", len(camisetas))

    if len(camisetas) < 10:
        raise RuntimeError(
            "No hay suficientes camisetas para aprender."
        )

    # ======================================
    # EXTRAER CARACTERISTICAS SIGLIP
    # ======================================

    print("Extrayendo caracteristicas SigLIP...")

    caracteristicas = []

    for inicio in range(0, len(camisetas), 8):

        lote = camisetas[inicio:inicio + 8]

        vectores = extraer_caracteristicas(lote)

        caracteristicas.append(vectores)

    datos = np.vstack(caracteristicas)

    histogramas = np.array(
        histogramas,
        dtype=np.float32
    )

    print("Dimensiones SigLIP:", datos.shape)

    # ======================================
    # REDUCIR DIMENSIONES CON UMAP
    # ======================================

    print("Aplicando UMAP...")
    import umap

    reductor = umap.UMAP(
        n_components=UMAP_COMPONENTES,
        n_neighbors=min(
            UMAP_VECINOS,
            len(datos) - 1
        ),
        min_dist=UMAP_DISTANCIA,
        metric="cosine",
        random_state=42
    )

    datos_reducidos = reductor.fit_transform(
        datos
    ).astype(np.float32)

    print("Dimensiones UMAP:", datos_reducidos.shape)

    # ======================================
    # AGRUPAR CON K-MEANS
    # ======================================

    print("Agrupando uniformes...")

    criterios = (
        cv2.TERM_CRITERIA_EPS +
        cv2.TERM_CRITERIA_MAX_ITER,
        100,
        0.001
    )

    _, etiquetas, centros_umap = cv2.kmeans(
        datos_reducidos,
        3,
        None,
        criterios,
        15,
        cv2.KMEANS_PP_CENTERS
    )

    etiquetas = etiquetas.flatten()

    cantidades = np.bincount(
        etiquetas,
        minlength=3
    )

    print("Muestras por grupo:", cantidades)

    orden = np.argsort(cantidades)[::-1]

    # Los dos grupos mayores son posibles equipos
    indices_equipos = orden[:2]
    indice_otro = orden[2]

    centros_equipos = centros_umap[indices_equipos]
    centro_otro = centros_umap[indice_otro]

    # ======================================
    # CENTROS ORIGINALES DE SIGLIP
    # ======================================

    centros_siglip = []

    for grupo in indices_equipos:

        vectores = datos[etiquetas == grupo]

        centro = np.mean(vectores, axis=0)

        centro /= max(
            np.linalg.norm(centro),
            1e-8
        )

        centros_siglip.append(centro)

    centros_siglip = np.array(
        centros_siglip,
        dtype=np.float32
    )

    # ======================================
    # HISTOGRAMAS HSV DE LOS EQUIPOS
    # ======================================

    histogramas_equipos = []

    for grupo in indices_equipos:

        muestras_equipo = histogramas[
            etiquetas == grupo
        ]

        histograma_promedio = np.mean(
            muestras_equipo,
            axis=0
        )

        histograma_promedio /= max(
            float(np.sum(histograma_promedio)),
            1e-8
        )

        histogramas_equipos.append(
            histograma_promedio
        )

    histogramas_equipos = np.array(
        histogramas_equipos,
        dtype=np.float32
    )

    # ======================================
    # RADIOS DE LOS GRUPOS UMAP
    # ======================================

    radios = []

    for grupo in indices_equipos:

        puntos = datos_reducidos[
            etiquetas == grupo
        ]

        distancias = np.linalg.norm(
            puntos - centros_umap[grupo],
            axis=1
        )

        radio = float(
            np.percentile(distancias, 90)
        )

        radios.append(max(radio, 0.1))

    radios = np.array(
        radios,
        dtype=np.float32
    )

    print("\nEquipos aprendidos:")
    print("Equipo A:", indices_equipos[0])
    print("Equipo B:", indices_equipos[1])
    print("Posible grupo ajeno:", indice_otro)
    otro_siglip = np.mean(datos[etiquetas == indice_otro], axis=0)
    np.savez_compressed(archivo_cache, firma=np.array(firma), centros=centros_siglip,
                        histogramas=histogramas_equipos, otro=otro_siglip)

    return (
        reductor,
        centros_equipos,
        centro_otro,
        centros_siglip,
        radios,
        histogramas_equipos,
        otro_siglip
    )

def clasificar_rapido(vector, histograma, centros_siglip, histogramas_equipos, otro_siglip):
    """Inferencia directa: UMAP solo se usa durante el aprendizaje inicial."""
    similitudes = centros_siglip @ vector
    equipo = int(np.argmax(similitudes))
    sim = float(similitudes[equipo])
    colores = [float(np.minimum(histograma, h).sum()) for h in histogramas_equipos]
    otro_normalizado = otro_siglip / max(float(np.linalg.norm(otro_siglip)), 1e-8)
    if float(otro_normalizado @ vector) > sim + .02:
        return 2, sim, colores[equipo]
    if sim < SIMILITUD_MINIMA or sim - float(similitudes[1 - equipo]) < MARGEN_SIGLIP:
        return None, sim, colores[equipo]
    if colores[1 - equipo] > colores[equipo] + .15:
        return None, sim, colores[equipo]
    return equipo, sim, colores[equipo]

def clasificar_camiseta(
    vector,
    reducido,
    histograma,
    centros,
    otro,
    centros_siglip,
    radios,
    histogramas_equipos
):
    """
    Clasifica con UMAP y SigLIP.
    HSV se utiliza como apoyo para detectar
    contradicciones claras de color.
    """

    # ======================================
    # UMAP: EQUIPO MAS CERCANO
    # ======================================

    distancias = np.linalg.norm(
        centros - reducido,
        axis=1
    )

    equipo_umap = int(np.argmin(distancias))

    distancia_equipo = float(
        distancias[equipo_umap]
    )

    distancia_otro = float(
        np.linalg.norm(otro - reducido)
    )

    # ======================================
    # SIGLIP: SIMILITUD DE CAMISETA
    # ======================================

    similitudes = centros_siglip @ vector

    equipo_siglip = int(np.argmax(similitudes))

    similitud_siglip = float(
        similitudes[equipo_siglip]
    )

    # Rechazar similitudes demasiado bajas
    if similitud_siglip < SIMILITUD_MINIMA:
        return None, similitud_siglip, None

    # UMAP y SigLIP deben coincidir
    if equipo_siglip != equipo_umap:
        return None, similitud_siglip, None

    # Diferencia entre los dos equipos SigLIP
    diferencia_siglip = float(
        similitudes[equipo_siglip]
        - similitudes[1 - equipo_siglip]
    )

    if diferencia_siglip < MARGEN_SIGLIP:
        return None, similitud_siglip, None

    # Descartar solo si UMAP esta muy lejos
    if distancia_equipo > (
        radios[equipo_umap] * FACTOR_DISTANCIA
    ):
        return None, similitud_siglip, None

    # Descartar si el tercer grupo es
    # claramente mas cercano
    if distancia_otro + 0.2 < distancia_equipo:
        return None, similitud_siglip, None

    # ======================================
    # HSV: COMPARACION DE COLOR
    # ======================================

    similitudes_hsv = []

    for referencia in histogramas_equipos:

        similitud = cv2.compareHist(
            histograma,
            referencia,
            cv2.HISTCMP_INTERSECT
        )

        similitudes_hsv.append(float(similitud))

    equipo_hsv = int(np.argmax(similitudes_hsv))

    # Similitud HSV con el equipo seleccionado
    similitud_hsv = float(
        similitudes_hsv[equipo_siglip]
    )

    # Si HSV discrepa, solo rechazamos cuando
    # el otro equipo tiene una ventaja muy clara
    if equipo_hsv != equipo_siglip:

        diferencia_hsv = (
            similitudes_hsv[equipo_hsv]
            - similitudes_hsv[equipo_siglip]
        )

        if (
            similitudes_hsv[equipo_hsv] >= 0.70
            and diferencia_hsv >= 0.20
        ):
            return (
                None,
                similitud_siglip,
                similitud_hsv
            )

    # HSV ahora es apoyo, no un filtro obligatorio
    return (
        equipo_siglip,
        similitud_siglip,
        similitud_hsv
    )
