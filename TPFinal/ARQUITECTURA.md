# Arquitectura del anÃ¡lisis de bÃ¡squet

La aplicación se inicia desde `basket-tracking/` con `python app_web.py`. La interfaz web permite elegir video, intervalo, modo y opciones del procesamiento; la consola que ejecuta el servidor muestra el progreso y los registros del anÃ¡lisis.

## Estructura

```text
TPFinal/
â”œâ”€â”€ ARQUITECTURA.md
â””â”€â”€ basket-tracking/
    â”œâ”€â”€ app_web.py, main.py, PIPELINE.md, README.md
    â”œâ”€â”€ deteccion/, equipos/, identidad/, cancha/
    â”œâ”€â”€ analitica/, video/, interfaz/, web/
    â”œâ”€â”€ modelos/, vendor/, tests/
    â”œâ”€â”€ botsort_jugadores.yaml, bytetrack_jugadores.yaml
    â””â”€â”€ referencias_cancha.json, requirements*.txt

Los resultados web se escriben en `TPFinal/resultados_web/`. Los videos de entrada y algunos pesos descargables se preparan localmente.
```

La implementaciÃ³n reside en los paquetes de la tabla. Los pesos, el YAML y el JSON de calibraciÃ³n conservan sus rutas.

## UbicaciÃ³n de las tÃ©cnicas

| Responsabilidad | ImplementaciÃ³n | Algoritmo y librerÃ­as |
|---|---|---|
| DetecciÃ³n de jugadores | [deteccion/jugadores.py](basket-tracking/deteccion/jugadores.py), `DetectorJugadores.detectar`, `DetectorJugadores.seguir`, `posible_jugador` | YOLO11s de Ultralytics detecta personas, clase 0. OpenCV y reglas geomÃ©tricas filtran tamaÃ±o, posiciÃ³n y apoyo de los pies. Los pesos son `yolo11s.pt`. |
| Pistas locales | [deteccion/jugadores.py](basket-tracking/deteccion/jugadores.py), `DetectorJugadores.seguir`; [botsort_jugadores.yaml](basket-tracking/botsort_jugadores.yaml) | BoT-SORT conserva pistas locales, usa compensaciÃ³n de cÃ¡mara y habilita ReID por apariencia. El archivo `bytetrack_jugadores.yaml` queda como alternativa. |
| DetecciÃ³n y reconocimiento de dorsal | [deteccion/regiones_apariencia.py](basket-tracking/deteccion/regiones_apariencia.py), `recortes_persona`; [deteccion/lector_dorsal.py](basket-tracking/deteccion/lector_dorsal.py), `LectorDorsal.leer`, `filtrar_lecturas`, `leer_busqueda` | Recorte del torso a resoluciÃ³n nativa, ampliaciÃ³n bicÃºbica de OpenCV y detecciÃ³n y lectura de texto con EasyOCR limitado a dÃ­gitos. Se filtra por confianza y tamaÃ±o relativo. |
| Consenso de dorsal | [deteccion/consenso_dorsales.py](basket-tracking/deteccion/consenso_dorsales.py), `ControlDorsales.registrar`, `confirmado`, `elegir` | Votos separados temporalmente, caducidad de lecturas y presupuesto de OCR por turno. |
| Apariencia regional y cabeza | [deteccion/regiones_apariencia.py](basket-tracking/deteccion/regiones_apariencia.py), `recortes_persona`, `descriptor_rapido`, `recortes_inferiores`, `similitud_inferior` | Recortes proporcionales de cuerpo, cabeza, torso, short, medias y zapatillas. Los descriptores rÃ¡pidos usan color y textura. El recorte de cabeza aporta una seÃ±al de apariencia. En la aplicaciÃ³n actual no hay detecciÃ³n de rostros, puntos faciales ni reconocimiento facial biomÃ©trico. |
| Uniformes e identificaciÃ³n de equipos | [equipos/aprendizaje_video.py](basket-tracking/equipos/aprendizaje_video.py), `aprender_uniformes_video`; [equipos/uniformes.py](basket-tracking/equipos/uniformes.py), `color_central`, `UniformesVideo.aprender`, `clasificar` | Muestreo de camisetas en cajas separadas, mediana de color CIELAB y K-means de OpenCV con dos grupos. La distancia a los centros y su margen determinan la asignaciÃ³n o el estado desconocido. |
| Uniformes calibrados y modo SigLIP | [equipos/uniformes_partido.py](basket-tracking/equipos/uniformes_partido.py), `clasificar_uniforme_azul_blanco`, `uniforme_blanco_central`; [equipos/clasificacion_siglip.py](basket-tracking/equipos/clasificacion_siglip.py), funciones de caracterÃ­sticas y clasificaciÃ³n | Reglas HSV opcionales del partido original. SigLIP Base Patch16-224, de Transformers y PyTorch, se activa con `--siglip`. El flujo normal asigna equipos mediante CIELAB o las reglas HSV del partido; UMAP/K-means queda como alternativa de cÃ³digo. |
| Tracking de identidades | [identidad/seguimiento_jugadores.py](basket-tracking/identidad/seguimiento_jugadores.py), `SeguimientoJugadores.actualizar`, `costo` | AsignaciÃ³n lineal de SciPy `linear_sum_assignment` sobre costos de movimiento, IoU, uniforme, dorsal y apariencia. Distingue el ID lÃ³gico del ID local de BoT-SORT. El modo individual usa las mismas reglas y filtra la identidad seleccionada para presentarla y calcular sus mÃ©tricas. |
| ReidentificaciÃ³n y recuperaciÃ³n de ID | [identidad/reidentificacion_osnet.py](basket-tracking/identidad/reidentificacion_osnet.py), `Reidentificador.extraer`; [identidad/seguimiento_jugadores.py](basket-tracking/identidad/seguimiento_jugadores.py), `similitud_reid`, `costo_reidentificacion`, `recuperar` | OSNet x0.25 con pesos MSMT17 extrae vectores de 512 componentes. PyTorch normaliza los vectores. El tracker compara galerÃ­as, similitud de regiones y dorsal para recuperar una identidad reservada. |
| RecuperaciÃ³n en el refinado | [identidad/recuperacion_dorsal.py](basket-tracking/identidad/recuperacion_dorsal.py), `observaciones_refinadas`, `recuperar_por_dorsal`; [identidad/reconciliacion_pistas.py](basket-tracking/identidad/reconciliacion_pistas.py), `resolver_cruces`, `reanudar_desde_dorsal` | Consenso OCR por tramo y reconciliaciÃ³n de pistas locales mediante movimiento, equipo, apariencia y, si estÃ¡ disponible, OSNet. |
| DetecciÃ³n de cancha | [cancha/deteccion_piso.py](basket-tracking/cancha/deteccion_piso.py), `obtener_contorno_cancha`, `pies_sobre_piso` | MÃ¡scara HSV de parquet, cierre morfolÃ³gico, envolvente convexa y rectÃ¡ngulo rotado de OpenCV. Este contorno orienta el filtrado de personas. |
| Referencias y homografÃ­a | [cancha/referencias.py](basket-tracking/cancha/referencias.py), `cargar_referencias`; [cancha/homografia.py](basket-tracking/cancha/homografia.py), `ProyeccionCancha.calibrar`, `actualizar`, `estimar`, `diagnosticar` | Cuatro correspondencias de una zona de la cancha permiten calcular la homografÃ­a con OpenCV. El flujo Ã³ptico piramidal Lucasâ€“Kanade y las correspondencias ORB actualizan la referencia. RANSAC valida la transformaciÃ³n. Se proyecta el apoyo de la caja a coordenadas mÃ©tricas. |
| Movimiento y cortes de cÃ¡mara | [video/movimiento_camara.py](basket-tracking/video/movimiento_camara.py), `MovimientoCamara.actualizar`, `trasladar_caja`, `centro_predicho` | ORB y estimaciÃ³n afÃ­n parcial con RANSAC para compensar el movimiento en la asociaciÃ³n de cajas. Los cambios de plano invalidan el contexto geomÃ©trico anterior. |
| Trayectorias | [analitica/trayectoria.py](basket-tracking/analitica/trayectoria.py), `RecorridoCancha.observar`, `trazar`, `cortar` | Acepta posiciones mÃ©tricas, filtra saltos incompatibles, separa segmentos y dibuja la cancha de 28 Ã— 15 m. |
| Distancia y velocidad | [analitica/trayectoria.py](basket-tracking/analitica/trayectoria.py), `RecorridoCancha.observar`; [analitica/metricas_movimiento.py](basket-tracking/analitica/metricas_movimiento.py), `resumir_movimiento` | Suma de distancias euclidianas entre posiciones consecutivas vÃ¡lidas. La velocidad media divide esa distancia por el tiempo de los intervalos medidos. La cobertura y el tiempo observado incluyen solo posiciones calibradas. |
| Mapa de calor | [analitica/mapa_calor.py](basket-tracking/analitica/mapa_calor.py), `guardar_mapa_calor` | Densidad de tiempo, suavizado gaussiano, normalizaciÃ³n y paleta Turbo de OpenCV. La cuadrÃ­cula del JSON resume permanencia por zonas de 2 m. |
| Procesamiento y salida MP4/CSV | [video/opciones.py](basket-tracking/video/opciones.py), `parsear_opciones`; [video/procesamiento_video.py](basket-tracking/video/procesamiento_video.py), `procesar_video`; [video/exportacion.py](basket-tracking/video/exportacion.py), `guardar_diagnostico`; [video/refinado_individual.py](basket-tracking/video/refinado_individual.py), `refinar_exportacion` | OpenCV lee y escribe video, NumPy opera sobre cajas y coordenadas, y los mÃ³dulos estÃ¡ndar CSV y JSON guardan el diagnÃ³stico. |
| Interfaz y visualizaciÃ³n | [interfaz/servidor_local.py](basket-tracking/interfaz/servidor_local.py), `Peticion.do_GET`, `do_POST`, `Aplicacion.procesar`; [interfaz/vista_individual.py](basket-tracking/interfaz/vista_individual.py), `VistaIndividual.presentar`, `registrar`; [interfaz/configuracion_escritorio.py](basket-tracking/interfaz/configuracion_escritorio.py), `configurar_video`; [web/app.js](basket-tracking/web/app.js), `cargarCuadro`, `mostrarResultados` | HTTP local de la biblioteca estÃ¡ndar, HTML/CSS/JS, `presentacion_individual.py` y `presentacion_equipos.py` producen los rÃ³tulos y recuadros. FFmpeg se usa si estÃ¡ disponible para preparar la copia del visor web. |

## Flujo de procesamiento

1. **Entrada.** La interfaz web carga un cuadro del video al segundo solicitado. El navegador envÃ­a el video, inicio, duraciÃ³n, clic normalizado y opciones. El servidor inicia el anÃ¡lisis y muestra sus logs en la terminal donde corre `app_web.py`.
2. **PreparaciÃ³n.** `procesar_video` abre el archivo, lee FPS y dimensiones, fija el intervalo e inicializa la detecciÃ³n, el tracker y los modelos opcionales. Si se selecciona el modo automÃ¡tico de uniformes, se muestrean camisetas al comienzo del intervalo.
3. **DetecciÃ³n por cuadro.** YOLO y BoT-SORT entregan cajas e IDs locales. BoT-SORT usa compensaciÃ³n de cÃ¡mara y ReID habilitado en su configuraciÃ³n; la aplicaciÃ³n tambiÃ©n estima el movimiento de cÃ¡mara, revisa cortes y filtra detecciones. Los recortes visuales y el color alimentan el clasificador de uniformes. OSNet y OCR aportan evidencia cuando estÃ¡n disponibles y habilitados.
4. **AsociaciÃ³n.** El tracker mantiene IDs lÃ³gicos, confirma identidades y conserva galerÃ­as para recuperaciones. En modo individual se selecciona una de las pistas y se renderiza su caja. Los cuadros sin observaciÃ³n vÃ¡lida quedan identificados como huecos.
5. **ProyecciÃ³n y acumulaciÃ³n.** La vista individual calibra o actualiza la homografÃ­a. Cuando hay una posiciÃ³n vÃ¡lida del elegido, `RecorridoCancha` acumula la trayectoria, la distancia y la permanencia. La ausencia de una posiciÃ³n interrumpe el segmento.
6. **ExportaciÃ³n y refinado.** La primera pasada produce el MP4, CSV y resultados individuales. El refinador revisa las pistas y los dorsales y resuelve tramos con los mecanismos de identidad existentes. Reexporta cuando corresponde segÃºn los controles existentes de identidad y mejora. El servidor ofrece video, recorrido, mapa de calor, CSV y estadÃ­sticas.
7. **VisualizaciÃ³n.** La web muestra cuadros preliminares durante el anÃ¡lisis y cambia al video procesado al terminar. La barra de progreso, la selecciÃ³n, los archivos y el diseÃ±o siguen el flujo existente.
cd TPFinal/basket-tracking
python app_web.py
```
