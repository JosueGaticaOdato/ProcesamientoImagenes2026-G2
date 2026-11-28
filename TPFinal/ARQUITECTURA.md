# Arquitectura del análisis de básquet

La aplicación principal vive en `version2/`. Desde la raíz se puede ejecutar con `python main.py`. También se puede invocar con `python version2/main.py`. La interfaz web se inicia con `python version2/app_web.py` y la modalidad de escritorio con `python main.py --interfaz`. La organización separa la captura y la presentación de las decisiones de visión artificial.

## Estructura

```text
TPFinal/
├── ARQUITECTURA.md
├── main.py                                       entrada de consola desde la raíz
├── version2/
│   ├── main.py, app_web.py, refinar_individual.py   entradas compatibles
│   ├── deteccion/                                 personas, regiones, lector y consenso de dorsal
│   ├── equipos/                                   aprendizaje y clasificación de uniformes
│   ├── identidad/                                 tracking, OSNet, cruces, OCR y SAM2
│   ├── cancha/                                    piso, referencias y homografía
│   ├── analitica/                                 trayectoria, estadísticas y calor
│   ├── video/                                     opciones, bucle, cámara, refinado y exportación
│   ├── interfaz/                                  HTTP local, escritorio y presentación
│   ├── web/                                       HTML, CSS y JavaScript existentes
│   ├── modelos/, vendor/                          pesos OSNet y código de terceros
│   ├── botsort_jugadores.yaml, bytetrack_jugadores.yaml, referencias_cancha.json
│   └── requirements.txt, requirements-opcionales.txt
└── resultados_web/                                salidas por corrida, generadas localmente
```

La implementación reside en los paquetes de la tabla. Los pesos, el YAML y el JSON de calibración conservan sus rutas.

## Ubicación de las técnicas

| Responsabilidad | Implementación | Algoritmo y librerías |
|---|---|---|
| Detección de jugadores | [deteccion/jugadores.py](version2/deteccion/jugadores.py), `DetectorJugadores.detectar`, `DetectorJugadores.seguir`, `posible_jugador` | YOLO11s de Ultralytics detecta personas, clase 0. OpenCV y reglas geométricas filtran tamaño, posición y apoyo de los pies. Los pesos son `yolo11s.pt`. |
| Pistas locales | [deteccion/jugadores.py](version2/deteccion/jugadores.py), `DetectorJugadores.seguir`; [botsort_jugadores.yaml](version2/botsort_jugadores.yaml) | BoT-SORT conserva pistas locales, usa compensación de cámara y habilita ReID por apariencia. El archivo `bytetrack_jugadores.yaml` queda como alternativa. |
| Detección y reconocimiento de dorsal | [deteccion/regiones_apariencia.py](version2/deteccion/regiones_apariencia.py), `recortes_persona`; [deteccion/lector_dorsal.py](version2/deteccion/lector_dorsal.py), `LectorDorsal.leer`, `filtrar_lecturas`, `leer_busqueda` | Recorte del torso a resolución nativa, ampliación bicúbica de OpenCV y detección y lectura de texto con EasyOCR limitado a dígitos. Se filtra por confianza y tamaño relativo. |
| Consenso de dorsal | [deteccion/consenso_dorsales.py](version2/deteccion/consenso_dorsales.py), `ControlDorsales.registrar`, `confirmado`, `elegir` | Votos separados temporalmente, caducidad de lecturas y presupuesto de OCR por turno. |
| Apariencia regional y cabeza | [deteccion/regiones_apariencia.py](version2/deteccion/regiones_apariencia.py), `recortes_persona`, `descriptor_rapido`, `recortes_inferiores`, `similitud_inferior`; [identidad/recuperacion_sam2.py](version2/identidad/recuperacion_sam2.py), `referencias_apariencia` | Recortes proporcionales de cuerpo, cabeza, torso, short, medias y zapatillas. Los descriptores rápidos usan color y textura. El recorte de cabeza aporta una señal de apariencia. En la aplicación actual no hay detección de rostros, puntos faciales ni reconocimiento facial biométrico. |
| Uniformes e identificación de equipos | [equipos/aprendizaje_video.py](version2/equipos/aprendizaje_video.py), `aprender_uniformes_video`; [equipos/uniformes.py](version2/equipos/uniformes.py), `color_central`, `UniformesVideo.aprender`, `clasificar` | Muestreo de camisetas en cajas separadas, mediana de color CIELAB y K-means de OpenCV con dos grupos. La distancia a los centros y su margen determinan la asignación o el estado desconocido. |
| Uniformes calibrados y modo SigLIP | [equipos/uniformes_partido.py](version2/equipos/uniformes_partido.py), `clasificar_uniforme_azul_blanco`, `uniforme_blanco_central`; [equipos/clasificacion_siglip.py](version2/equipos/clasificacion_siglip.py), `obtener_histograma_hsv`, `obtener_caracteristicas`, `aprender_equipos`, `clasificar_rapido`, `clasificar_camiseta` | Reglas HSV opcionales del partido original. SigLIP Base Patch16-224, de Transformers y PyTorch, puede aportar vectores de camiseta con `--siglip`. El aprendizaje alternativo con UMAP y K-means permanece en el código. El bucle principal de esta versión asigna equipos mediante CIELAB o las reglas HSV del partido. |
| Tracking de identidades | [identidad/seguimiento_jugadores.py](version2/identidad/seguimiento_jugadores.py), `SeguimientoJugadores.actualizar`, `costo` | Asignación lineal de SciPy `linear_sum_assignment` sobre costos de movimiento, IoU, uniforme, dorsal y apariencia. Distingue el ID lógico del ID local de BoT-SORT. El modo individual usa las mismas reglas y filtra la identidad seleccionada para presentarla y calcular sus métricas. |
| Reidentificación y recuperación de ID | [identidad/reidentificacion_osnet.py](version2/identidad/reidentificacion_osnet.py), `Reidentificador.extraer`; [identidad/seguimiento_jugadores.py](version2/identidad/seguimiento_jugadores.py), `similitud_reid`, `costo_reidentificacion`, `recuperar` | OSNet x0.25 con pesos MSMT17 extrae vectores de 512 componentes. PyTorch normaliza los vectores. El tracker compara galerías, similitud de regiones y dorsal para recuperar una identidad reservada. |
| Recuperación en el refinado | [identidad/recuperacion_dorsal.py](version2/identidad/recuperacion_dorsal.py), `observaciones_refinadas`, `recuperar_por_dorsal`; [identidad/reconciliacion_pistas.py](version2/identidad/reconciliacion_pistas.py), `resolver_cruces`, `reanudar_desde_dorsal`; [identidad/recuperacion_sam2.py](version2/identidad/recuperacion_sam2.py), `rellenar_sam2`, `buscar_reapariciones` | Consenso OCR por tramo, comparación de trayectorias entre extremos confirmados y propagación de máscara opcional con SAM 2.1 Tiny, validada con geometría y apariencia. |
| Detección de cancha | [cancha/deteccion_piso.py](version2/cancha/deteccion_piso.py), `obtener_contorno_cancha`, `pies_sobre_piso` | Máscara HSV de parquet, cierre morfológico, envolvente convexa y rectángulo rotado de OpenCV. Este contorno orienta el filtrado de personas. |
| Referencias y homografía | [cancha/referencias.py](version2/cancha/referencias.py), `cargar_referencias`; [cancha/homografia.py](version2/cancha/homografia.py), `ProyeccionCancha.calibrar`, `actualizar`, `estimar`, `diagnosticar` | Cuatro correspondencias de una zona de la cancha permiten calcular la homografía con OpenCV. El flujo óptico piramidal Lucas–Kanade y las correspondencias ORB actualizan la referencia. RANSAC valida la transformación. Se proyecta el apoyo de la caja a coordenadas métricas. |
| Movimiento y cortes de cámara | [video/movimiento_camara.py](version2/video/movimiento_camara.py), `MovimientoCamara.actualizar`, `trasladar_caja`, `centro_predicho` | ORB y estimación afín parcial con RANSAC para compensar el movimiento en la asociación de cajas. Los cambios de plano invalidan el contexto geométrico anterior. |
| Trayectorias | [analitica/trayectoria.py](version2/analitica/trayectoria.py), `RecorridoCancha.observar`, `trazar`, `cortar` | Acepta posiciones métricas, filtra saltos incompatibles, separa segmentos y dibuja la cancha de 28 × 15 m. |
| Distancia y velocidad | [analitica/trayectoria.py](version2/analitica/trayectoria.py), `RecorridoCancha.observar`; [analitica/metricas_movimiento.py](version2/analitica/metricas_movimiento.py), `resumir_movimiento` | Suma de distancias euclidianas entre posiciones consecutivas válidas. La velocidad media divide esa distancia por el tiempo de los intervalos medidos. La cobertura y el tiempo observado incluyen solo posiciones calibradas. |
| Mapa de calor | [analitica/mapa_calor.py](version2/analitica/mapa_calor.py), `guardar_mapa_calor` | Densidad de tiempo, suavizado gaussiano, normalización y paleta Turbo de OpenCV. La cuadrícula del JSON resume permanencia por zonas de 2 m. |
| Procesamiento y salida MP4/CSV | [video/opciones.py](version2/video/opciones.py), `parsear_opciones`; [video/procesamiento_video.py](version2/video/procesamiento_video.py), `procesar_video`; [video/exportacion.py](version2/video/exportacion.py), `guardar_diagnostico`; [video/refinado_individual.py](version2/video/refinado_individual.py), `refinar_exportacion` | OpenCV lee y escribe video, NumPy opera sobre cajas y coordenadas, y los módulos estándar CSV y JSON guardan el diagnóstico. |
| Interfaz y visualización | [interfaz/servidor_local.py](version2/interfaz/servidor_local.py), `Peticion.do_GET`, `do_POST`, `Aplicacion.procesar`; [interfaz/vista_individual.py](version2/interfaz/vista_individual.py), `VistaIndividual.presentar`, `registrar`; [interfaz/configuracion_escritorio.py](version2/interfaz/configuracion_escritorio.py), `configurar_video`; [web/app.js](version2/web/app.js), `cargarCuadro`, `mostrarResultados` | HTTP local de la biblioteca estándar, HTML/CSS/JS, Tkinter y ventanas de OpenCV. `presentacion_individual.py` y `presentacion_equipos.py` producen los rótulos y recuadros. FFmpeg se usa si está disponible para preparar la copia del visor web. |

## Flujo de procesamiento

1. **Entrada.** La interfaz web carga un cuadro del video al segundo solicitado. El navegador envía el video, inicio, duración, clic normalizado y opciones. El servidor lanza el mismo script que usa la consola. En escritorio, `--interfaz` solicita video e intervalo antes de iniciar.
2. **Preparación.** `procesar_video` abre el archivo, lee FPS y dimensiones, fija el intervalo e inicializa la detección, el tracker y los modelos opcionales. Si se selecciona el modo automático de uniformes, se muestrean camisetas al comienzo del intervalo.
3. **Detección por cuadro.** YOLO y BoT-SORT entregan cajas e IDs locales. BoT-SORT usa compensación de cámara y ReID habilitado en su configuración; la aplicación también estima el movimiento de cámara, revisa cortes y filtra detecciones. Los recortes visuales y el color alimentan el clasificador de uniformes. OSNet y OCR aportan evidencia cuando están disponibles y habilitados.
4. **Asociación.** El tracker mantiene IDs lógicos, confirma identidades y conserva galerías para recuperaciones. En modo individual se selecciona una de las pistas y se renderiza su caja. Los cuadros sin observación válida quedan identificados como huecos.
5. **Proyección y acumulación.** La vista individual calibra o actualiza la homografía. Cuando hay una posición válida del elegido, `RecorridoCancha` acumula la trayectoria, la distancia y la permanencia. La ausencia de una posición interrumpe el segmento.
6. **Exportación y refinado.** La primera pasada produce el MP4, CSV y resultados individuales. El refinador revisa las pistas y los dorsales y puede usar SAM2. Reexporta cuando corresponde según los controles existentes de identidad y mejora. El servidor ofrece video, recorrido, mapa de calor, CSV y estadísticas.
7. **Visualización.** La web muestra cuadros preliminares durante el análisis y cambia al video procesado al terminar. La barra de progreso, la selección, los archivos y el diseño siguen el flujo existente.

## Dependencias y comprobación

En el análisis individual con lectura de dorsales activada, [deteccion/lector_dorsal.py](version2/deteccion/lector_dorsal.py) intenta EasyOCR primero. Si no obtiene una lectura válida y están disponibles los pesos locales, [deteccion/lector_parseq.py](version2/deteccion/lector_parseq.py) usa PARSeq entrenado para dorsales de SoccerNet. Exige el mismo número en el torso completo y en un recorte central, con un umbral de 0,95 en ambos. El consenso temporal existente sigue exigiendo varias lecturas antes de confirmar una identidad.

Las dependencias base están en [requirements.txt](version2/requirements.txt). EasyOCR, Transformers y UMAP están en [requirements-opcionales.txt](version2/requirements-opcionales.txt). Los CSV separan el cuadro relativo del segundo absoluto del video original.

En la reorganización pasaron las 109 pruebas existentes antes y después. Se probó el modo grupal por consola y se procesaron desde la web los 600 cuadros del caso del 7, desde el segundo 5 y con duración de 20 s. El MP4, ambos mapas y el JSON coincidieron byte por byte con la referencia. Los cuadros, IDs de pista y coordenadas de las 160 cajas seleccionadas también coincidieron.

```powershell
python version2/main.py --help
python version2/app_web.py --sin-abrir
```
