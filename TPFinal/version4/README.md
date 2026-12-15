# TPFinal · Versión 4

Seguimiento de jugadores de básquet con YOLO11s, BoT-SORT y asociación de identidades lógicas. La aplicación web local permite cargar un video, elegir el inicio y la duración y analizar a un jugador, a su equipo o a todos los jugadores.

## Ejecutar la web

Desde `TPFinal/version4`, con Python 3.10 o posterior:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -r requirements-opcionales.txt
.\.venv\Scripts\python.exe app_web.py
```

La segunda instalación es opcional. Agrega EasyOCR para leer dorsales y usar su consenso como evidencia de identidad. Para seguir por color, textura y OSNet alcanza con `requirements.txt`. Colocá los pesos oficiales `yolo11s.pt` en `version4/`. Los pesos de OSNet x0.25 entrenado en MSMT17 están incluidos en `modelos/`, y la licencia del código de OSNet está en `vendor/`.

Abrí [la interfaz local](http://127.0.0.1:8765). Elegí un video de `TPFinal/` o `version4/`, o usá **Abrir otro video…**. Marcá el segundo inicial y elegí la duración o **Hasta el final del video**. En modo individual o por equipo, hacé clic en el jugador de referencia antes de iniciar. La interfaz permite activar OCR, OSNet y el preset de uniformes azul y blanco.

Cada análisis queda en `version4/resultados_web/` con su propio registro `proceso.log`. Con FFmpeg en el `PATH`, la web genera `visor.mp4` en H.264 para el reproductor y mantiene `video.mp4` para descargar.

Ultralytics ejecuta YOLO11s y BoT-SORT. PyTorch ejecuta OSNet, SciPy resuelve la asignación y OpenCV procesa las imágenes y el video. NumPy maneja cajas, matrices y descriptores. `lap` y Torchvision son dependencias de ejecución del tracker y del detector. Pillow se usa para dibujar nombres con tildes en el video individual.

## Pipeline

| Paso | Etapa | Implementación |
| --- | --- | --- |
| 1 | Video, tramo, modo y opciones desde la web | `web/`, `interfaz/servidor_local.py` y `interfaz/trabajos_web.py` |
| 2 | Leer FPS y dimensiones y posicionar la captura | `video/lectura.py` |
| 3 | Estimar movimiento por ORB y RANSAC, detectar cortes y buscar el piso por HSV y morfología | `cancha/movimiento.py`, `cancha/estado_camara.py` y `cancha/deteccion_piso.py` |
| 4 | Detectar personas mediante YOLO durante el muestreo | `deteccion/jugadores.py` |
| 5 | Muestrear hasta ocho instantes de los primeros 2,5 segundos del tramo. La mediana central de cada camiseta en CIELAB alimenta K-means++ para dos equipos. Los perfiles ambiguos quedan sin confirmar | `equipos/aprendizaje_video.py` y `equipos/uniformes.py` |
| 6 | Recorrer cuadros con YOLO11s y BoT-SORT, que entrega IDs locales | `video/procesamiento_video.py` y `botsort_jugadores.yaml` |
| 7 | Filtrar cajas por piso y apoyo estimado, quitar duplicados por IoU y recortar camiseta, cabeza, short, medias y calzado. En el preset azul y blanco se clasifica por reglas HSV. En modo automático se comparan los perfiles CIELAB. El histograma HSV se conserva como evidencia de apariencia | `deteccion/cajas.py`, `deteccion/regiones_apariencia.py` y `equipos/` |
| 8 | Calcular el descriptor rápido en el flujo habitual, sumar embeddings de OSNet cuando está activo y sumar consenso de dorsal cuando hay OCR | `identidad/evidencia.py`, `identidad/reidentificacion_osnet.py` y `deteccion/consenso_dorsales.py` |
| 9 | Asociar detecciones e identidades con SciPy. Los costos combinan movimiento, IoU, equipo, apariencia y dorsal. El historial y las galerías permiten recuperar IDs y conservar candidatos pendientes | `identidad/seguimiento_jugadores.py`, `identidad/asociacion.py` y `identidad/memoria.py` |
| 10 | Aplicar el filtro de modo y rotular los cuadros | `interfaz/resultado_cuadro.py` y `interfaz/vista_individual.py` |
| 11 | Proyectar el apoyo por homografía y actualizarla por Lucas–Kanade u ORB. Acumular recorrido, distancia, velocidad y tiempo por zonas cuando la proyección es válida | `cancha/homografia.py`, `cancha/referencias.py` y `analitica/` |
| 12 | Escribir MP4, CSV, JSON e imágenes y revisar reapariciones en modo individual | `video/exportacion.py`, `video/refinado_individual.py` e `identidad/resolucion_cruces.py` |
| 13 | Publicar la vista preliminar, el progreso y los resultados, incluida la copia H.264 cuando hay FFmpeg | `interfaz/avance_web.py`, `interfaz/trabajos_web.py` y `web/` |

El bucle vive en `Corrida.procesar_cuadro`. Cada corrida tiene su captura, detector, estado de cámara, cachés de apariencia, historial de identidad y exportador. Los índices de cuadro de las exportaciones se cuentan desde el cuadro inicial del tramo, empezando en cero. `segundo_video` se refiere al tiempo del archivo original. El modo por equipo muestra jugadores cuando el equipo elegido tiene evidencia suficiente.

## Qué analiza HSV

- **Para clasificar el equipo con el preset azul y blanco**, se usa la camiseta. El recorte toma el 60 % central del ancho de la caja y va del 18 % al 55 % de su alto. Las reglas miden las proporciones de azul, blanco y gris y la mediana del brillo. Cuando hay un recorte válido del short, su brillo y proporción de blanco pueden descartar una clasificación contradictoria.
- **Para comparar apariencia**, el descriptor separa tres franjas horizontales y aplica una máscara elíptica por franja. Cuando la cancha respalda una muestra HSV tomada bajo los pies, descarta píxeles periféricos parecidos al piso y protege el centro del recorte.
- Cada franja aporta un histograma H–S, un histograma de brillo, momentos de color HSV y textura LBP sobre V. Los momentos de H usan estadística circular, incluida la asimetría de los residuos respecto del tono medio. Los descriptores de camiseta, cuerpo, cabeza, shorts, medias y calzado se comparan por coseno.
- La camiseta aporta además un histograma H–S ponderado, comparado mediante la afinidad de Bhattacharyya, y una paleta de hasta dos colores extraídos con K-means en HSV circular. La paleta guarda la proporción de cada color y se compara por distancia de transporte para aportar un costo acotado, incluso si los colores intercambian su orden.
- **En el modo automático**, el equipo se asigna por la mediana del color central de la camiseta en CIELAB y su distancia a los perfiles aprendidos con K-means++. La mediana CIELAB usa el recorte central y excluye fondo periférico cuando se puede estimar. La paleta HSV aporta evidencia de asociación de pistas.

## Reapariciones en modo individual

Si el jugador se pierde, cambia de ID local o cruza con otra persona, la vista queda en pausa. El ID lógico se valida de nuevo con tres cuadros claros consecutivos, descriptores OSNet recalculados y una diferencia suficiente frente a otros candidatos. Un dorsal confirmado del mismo equipo también permite reanudar. Con OSNet y OCR desactivados, el modo individual mantiene la continuidad visible y deja pendientes las reapariciones. El refinado conserva los huecos marcados como identidad pendiente. Una pista ya confirmada puede continuar durante un solape leve y breve si su caja sigue siendo inequívoca. Esos cuadros aparecen como solape parcial y quedan fuera de la galería y de las mediciones de cancha.

Se compara el perfil de color por franjas entre la rodilla y el tobillo cuando la caja tiene resolución suficiente, las piernas se distinguen del piso y el solapamiento es bajo. Esto ayuda a distinguir medias de distinto largo o color. Una diferencia consistente frente a varias observaciones confiables puede frenar la asociación, incluso si BoT-SORT mantiene el mismo ID local. Un dorsal confirmado del mismo equipo se evalúa primero.

Para distinguir el calzado se estima por separado su color en la parte inferior de la caja, si tiene suficiente resolución y se distingue del piso. La comparación requiere varias observaciones limpias y aporta una penalización acotada al costo de asociación.

El diagnóstico por cuadro incluye la cantidad de perfiles y colores de calzado disponibles y de candidatos rechazados por esta evidencia. Si el perfil es insuficiente, la asociación usa las otras señales. Los rechazos se conservan en el CSV de pistas y durante el refinado.

## Diagnóstico visual de identidad

En modo individual, activá **Mostrar diagnóstico visual** junto a las opciones de cancha. La vista preliminar dibuja los candidatos principales sobre los cuadros originales. Cada caja muestra su ID local (`T`). Verde marca al jugador confirmado, celeste al candidato autorizado por la validación de reaparición, ámbar a un candidato evaluado por apariencia y gris a una detección sin puntaje de apariencia. Las cajas grises también indican descartes previos por el filtro de jugador, duplicados u otros filtros. El panel muestra el segundo original, la similitud OSNet propia y la del mejor rival conocido, los cuadros de confirmación y el motivo de descarte o espera. `YOLO / Evaluadas` indica cuántas cajas llegaron desde YOLO y cuántas pasaron a la validación de identidad.

Al terminar, el reproductor permite alternar entre el video normal y el diagnóstico. `video_depuracion.mp4` muestra la primera pasada cuadro por cuadro. `reaparicion.jsonl` guarda una línea por cuadro con todos los candidatos evaluados, cajas, puntajes y decisiones de la validación y la asignación, incluida la afinidad HSV y la distancia de paletas cuando se comparan. Desde consola se activa con `--depurar-reaparicion` junto con `--individual`.

## Calibración de cancha

La web carga automáticamente las referencias incluidas cuando reconoce el video por su huella. Para otro video, adjuntá un JSON en modo individual. En cada referencia anotá un segundo del video original, un sector de la cancha y cuatro pares normalizados `[x, y]` en orden superior izquierdo, superior derecho, inferior derecho e inferior izquierdo.

```json
{
  "referencias": [
    {
      "segundo": 23.0,
      "sector": "completa",
      "puntos": [[0.20, 0.34], [0.72, 0.34], [0.91, 0.85], [0.07, 0.85]]
    }
  ]
}
```

Los valores del ejemplo son ilustrativos. Los sectores admitidos son `completa`, `izquierda`, `derecha`, `entre pinturas`, `pintura izquierda` y `pintura derecha`. Marcá **Cámara fija** para tomas sin paneo, zoom ni cortes. En tomas móviles, el seguimiento sigue funcionando cuando se pierde la calibración. Las métricas en metros se limitan a los cuadros que conservan una proyección válida y una observación del jugador.

## Archivos generados

| Archivo | Contenido |
| --- | --- |
| `video.mp4` y `visor.mp4` | Video anotado y copia opcional para el navegador |
| `trayectorias.csv` | Observaciones con ID lógico. En modo individual incluye el contexto de otros jugadores para el refinado |
| `pistas_locales.csv` | Cajas aptas para asociación con ID del tracker, incluidas las de identidad lógica pendiente |
| `metricas.csv` y `diagnostico.json` | Conteos, cortes, OCR y tiempos de procesamiento por cuadro |
| `resumen_tracking.json` y `uniformes.json` | Resumen del tramo y centros CIELAB en modo automático |
| `estadisticas_individual.json`, `recorrido_individual.png` y `mapa_calor_individual.png` | Métricas y visualizaciones del jugador seleccionado |
| `jugador_refinado.csv` | Observaciones del jugador elegido y su fuente cuando el refinado actualiza la exportación |

Los CSV conservan el nombre de columna histórico `id_bytetrack` para el ID local, que en esta versión corresponde a BoT-SORT. El ID lógico se guarda como `id` y es el que sigue el modo individual.

## Consola

```powershell
.\.venv\Scripts\python.exe main.py --video partido.mp4 --inicio 23 --segundos 12 --salida resultado.mp4
.\.venv\Scripts\python.exe main.py --video partido.mp4 --inicio 23 --segundos 12 --individual --seleccion 0.42 0.61 --calibracion marcas.json --salida jugador.mp4
```

Usá `--segundos 0` para llegar hasta el final, `--equipo --seleccion X Y` para filtrar un equipo y `--help` para ver otras opciones. En modo individual o por equipo, la consola requiere `--seleccion X Y` con coordenadas relativas al cuadro inicial. En la web, elegí el jugador con un clic. La consola permite excluir una franja inferior con `--excluir-franja-inferior` cuando el marcador de TV ocupa parte de la imagen.
