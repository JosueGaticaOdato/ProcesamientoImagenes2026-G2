# Pipeline de Basket Tracking

Este documento describe el recorrido implementado en esta carpeta, desde la elección del video hasta los resultados. Distingue la interfaz de entrada de los pasos comunes de procesamiento. Las tecnologías listadas son las que aparecen en las dependencias o en el código activo del proyecto.

## Vista general

```mermaid
flowchart TD
    A[Video + intervalo + modo] --> B[Lectura de cuadros con OpenCV]
    B --> C[YOLO11s detecta personas]
    C --> D[BoT-SORT asigna pistas locales]
    D --> E[Filtrado de cancha y regiones de apariencia]
    E --> F[Clasificación de uniformes]
    E --> G[Pose y OCR opcionales]
    F --> H[Asociación de identidad y reidentificación]
    G --> H
    D --> H
    H --> I{Modo individual?}
    I -->|Sí| J[Proyección a cancha y recorrido]
    I -->|Equipo o todos| K[Presentación de jugadores]
    J --> L[MP4 + CSV/JSON + mapas]
    K --> L
    L --> M[Resultados locales o visor web]
```

## Etapas, archivos y tecnologías

| Paso | Qué hace el proyecto | Archivos utilizados | Tecnologías efectivamente usadas |
|---|---|---|---|
| 1. Entrada y configuración | Recibe el video, segundo inicial, duración, destino, modo (`individual`, `equipo` o todos) y opciones del procesamiento desde la interfaz web. | `basket-tracking/app_web.py`, `basket-tracking/video/opciones.py`, `basket-tracking/interfaz/servidor_local.py`, `basket-tracking/web/index.html`, `basket-tracking/web/app.js`, `basket-tracking/web/estilos.css` | Python y `argparse`; servidor HTTP local de la biblioteca estándar, HTML, CSS y JavaScript. |
| 2. Lectura y preparación | Abre el video, obtiene FPS, tamaño y cuadros del tramo, y prepara el MP4 de salida. | `video/procesamiento_video.py`, `video/opciones.py` | OpenCV (`VideoCapture`, `VideoWriter`), NumPy y PyTorch para seleccionar CPU/GPU. |
| 3. Detección de personas | Encuentra jugadores por cuadro y filtra detecciones por geometría y posición. | `deteccion/jugadores.py`, `yolo11s.pt` | YOLO11s mediante Ultralytics y PyTorch; OpenCV y NumPy para las cajas y filtros. |
| 4. Pistas locales | Conecta detecciones entre cuadros y produce IDs de tracker. | `deteccion/jugadores.py`, `botsort_jugadores.yaml` (configuración activa), `bytetrack_jugadores.yaml` (alternativa) | BoT-SORT de Ultralytics; compensación de cámara y ReID configurados en YAML. |
| 5. Cancha y regiones del jugador | Estima el piso/contorno para filtrar detecciones y extrae camiseta, torso, cabeza, short, medias y calzado para comparar apariencia. | `cancha/deteccion_piso.py`, `deteccion/regiones_apariencia.py`, `deteccion/pose_individual.py`, `deteccion/mascaras_pose.py`, `modelos/yolo11s-pose.pt` | OpenCV y NumPy; YOLO11s-Pose y PyTorch cuando el modelo local está disponible. `--sin-pose` usa regiones fijas. |
| 6. Equipos y apariencia | Aprende perfiles de camisetas del video o aplica la calibración azul/blanco. Puede puntuar apariencia con OSNet y descriptores visuales; SigLIP existe como modo explícito. | `equipos/aprendizaje_video.py`, `equipos/uniformes.py`, `equipos/uniformes_partido.py`, `equipos/verificacion_torso.py`, `equipos/clasificacion_siglip.py`, `modelos/osnet_x025_msmt17.pth`, `vendor/osnet.py`, `vendor/LICENSE.osnet.txt` | OpenCV/NumPy para color CIELAB, HSV y textura; PyTorch para OSNet; Transformers/PyTorch solo con `--siglip`. No se requiere UMAP en el recorrido normal. |
| 7. Dorsales (opcional) | Lee dígitos en el torso y acumula votos antes de confirmar el número. El modo individual puede habilitar OCR; la disponibilidad del lector depende de las dependencias y modelos locales. | `deteccion/lector_dorsal.py`, `deteccion/consenso_dorsales.py`, `deteccion/lector_parseq.py`, `modelos/parseq_local/` (si está instalado) | EasyOCR; OpenCV para preparar recortes; PARSeq/PyTorch y sus archivos locales como alternativa opcional. |
| 8. Identidad y recuperación | Asocia IDs lógicos con pistas de BoT-SORT; evalúa movimiento, uniforme, apariencia, dorsal, oclusiones, cruces y reentradas. | `identidad/seguimiento_jugadores.py`, `identidad/seguimiento_individual.py`, `identidad/movimiento_individual.py`, `identidad/reidentificacion_osnet.py`, `identidad/coexistencia.py`, `identidad/memoria_companeros.py`, `identidad/vistas_recientes.py`, `identidad/reentrada.py`, `identidad/recuperacion_dorsal.py`, `identidad/reconciliacion_pistas.py`, `identidad/confianza_temporal.py`, `identidad/intercambio_pistas.py`, `deteccion/consenso_dorsales.py` | SciPy (`linear_sum_assignment`), NumPy, OpenCV y PyTorch/OSNet cuando está disponible. |
| 9. Cámara y proyección individual | Compensa movimiento y cortes; cuando hay referencias de cancha, proyecta el apoyo del jugador a coordenadas métricas y acumula el recorrido. | `video/movimiento_camara.py`, `cancha/referencias.py`, `cancha/homografia.py`, `referencias_cancha.json`, `interfaz/vista_individual.py`, `analitica/trayectoria.py` | OpenCV (ORB, flujo óptico, homografía y RANSAC), NumPy. La cancha se modela en 28 × 15 m. |
| 10. Métricas y exportación | Renderiza jugadores o jugador seleccionado, acumula distancia/velocidad/zonas y guarda salidas diagnósticas. | `interfaz/presentacion_individual.py`, `interfaz/presentacion_equipos.py`, `analitica/metricas_movimiento.py`, `analitica/mapa_calor.py`, `video/exportacion.py`, `video/procesamiento_video.py` | OpenCV y NumPy; CSV y JSON de la biblioteca estándar. Salidas: MP4, `metricas.csv`, `trayectorias.csv`, `pistas_locales.csv`, `uniformes.json` y, en individual, recorrido, mapa de calor y estadísticas. |
| 11. Refinado opcional y entrega web | El refinador puede revisar una exportación individual. La web recibe avances, sirve el video y los artefactos; si FFmpeg está instalado, prepara `visor.mp4` para el navegador. | `refinar_individual.py`, `video/refinado_individual.py`, `interfaz/servidor_local.py`, `web/app.js` | Python, OpenCV, CSV, JSON, HTTP local y `ffmpeg` solo si está disponible. |

## Flujo interno del cuadro

1. `video/procesamiento_video.py` obtiene un cuadro desde el segundo configurado.
2. YOLO detecta personas y BoT-SORT les asigna pistas locales. Los filtros de piso y caja descartan detecciones no aptas.
3. Para las detecciones válidas se calculan uniformes y descriptores de apariencia. En el modo individual se usan además pose, OCR y OSNet según sus opciones y disponibilidad.
4. Los módulos de `identidad/` deciden continuidad o recuperación. Si la evidencia es insuficiente, el estado queda en búsqueda y no se añade una posición falsa al recorrido.
5. En modo individual, `VistaIndividual` calibra/actualiza la homografía y `RecorridoCancha` acumula observaciones métricas válidas.
   Para el dibujo, `cancha/minimapa.py` lee el perfil opcional `minimapa` de la primera referencia del video. Cada ancla indica el segundo, el sector y cuatro puntos en la resolución del perfil. Durante el paneo se interpolan las proyecciones de cuatro marcas comunes entre anclas separadas por un segundo como máximo. Fuera del paneo se admite una extensión limitada de la zona calibrada si hay una posición reciente y el desplazamiento es compatible. La selección de cámara fija o de una franja inferior explícita desactiva este complemento en el procesamiento principal.
6. El render se escribe en MP4 y los diagnósticos tabulares se guardan junto a la salida. La interfaz web presenta los artefactos de esa corrida.

## Dependencias del pipeline

Las dependencias base están en `requirements.txt`: NumPy, OpenCV, Pillow, SciPy, PyTorch, torchvision, Ultralytics y lap.
