# TPFinal — Versión 2

La [arquitectura del proyecto](../ARQUITECTURA.md) ubica cada técnica y describe el flujo desde la entrada de video hasta la exportación.

Versión del seguimiento de jugadores con YOLO11s, BoT-SORT con ReID, clasificación HSV, asociación temporal adicional, compensación de cámara y apariencia OSNet. Incluye OCR opcional de dorsales y la alternativa SigLIP.

## Preparación

Desde esta carpeta, en Windows con Python instalado:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Para habilitar OCR, SigLIP y el aprendizaje automático de uniformes, instalar también las dependencias opcionales:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-opcionales.txt
```

Las dependencias indican los paquetes necesarios; no constituyen un entorno bloqueado a versiones exactas. La instalación de PyTorch debe ser compatible con el equipo si se desea usar GPU.

## Video de entrada

Colocar en esta carpeta el archivo **`video_recortado.mp4`** utilizado por el proyecto o indicar otro archivo con `--video`. Por defecto, los perfiles de uniforme se aprenden del video. `--uniformes-azul-blanco` activa las reglas del partido original. Para proyectar otro video en la cancha 2D se necesita una referencia de calibración válida.

No reemplazarlo por otro recorte suponiendo que conserva los mismos tiempos: el segundo inicial se refiere al archivo de entrada concreto.

## Ejecutar

Prueba por defecto: 12 segundos desde el segundo 23, sin OCR y con OSNet.

```powershell
.\.venv\Scripts\python.exe main.py
```

Con OCR:

```powershell
.\.venv\Scripts\python.exe main.py --inicio 23 --segundos 30 --verificar-dorsales --salida resultado_con_ocr.mp4
```

Hasta el final, desde el segundo 23:

```powershell
.\.venv\Scripts\python.exe main.py --inicio 23 --segundos 0 --salida resultado_completo.mp4
```

El detector principal usa los pesos oficiales `yolo11s.pt`. Preparalos localmente
en `version2/`. Los pesos de OSNet están en `modelos/osnet_x025_msmt17.pth` y su
arquitectura y licencia en `vendor/`. EasyOCR y SigLIP pueden descargar sus modelos
al utilizarse por primera vez.

## Seguimiento individual interactivo

### Postura y color del piso

En el modo individual, la web y la consola usan los [pesos oficiales YOLO11s-Pose](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-pose.pt) en `modelos/yolo11s-pose.pt`. Para comparar con la extracción clásica, agregá `--sin-pose` al comando de seguimiento. El modelo auxiliar requiere tiempo de inferencia adicional, especialmente en CPU.

1. En el clic se obtiene una referencia. Durante la continuidad se muestrea al elegido cada tres cuadros y en los turnos de OCR y OSNet. Durante la búsqueda se procesan también candidatos compatibles. Si hay dos esqueletos igualmente plausibles dentro del recorte, se descarta la pose.
2. Las articulaciones delimitan el torso, la cabeza y, por separado, el short, la media y el calzado de cada lado. La zona del calzado es una estimación alrededor del tobillo. Los píxeles compartidos con otra caja se excluyen. La confianza de los puntos y el área visible determinan la calidad de cada región.
3. Se estima el fondo local en CIELAB a ambos lados del jugador y a distintas alturas. La máscara da más peso al centro de la región y reduce gradualmente el de los colores parecidos al fondo. Se calculan histogramas ponderados de HSV y textura sobre V.
4. Se comparan regiones compartidas y se redistribuyen los pesos según su visibilidad. Si faltan puntos fiables o no hay suficiente información común se usan los descriptores clásicos. OSNet sigue recibiendo el recorte original. El OCR puede reintentar la lectura sobre el torso rectificado.

En `metricas.csv`, `pose_activa` indica si el modelo está disponible, `regiones_pose` enumera las regiones extraídas de la caja aceptada y `partes_pose_comparadas` cuenta las regiones comunes del candidato evaluado en la recuperación. Una celda vacía puede corresponder a un cuadro sin muestreo o sin candidato.

### Interfaz web local

Desde `TPFinal`, ejecutá:

```powershell
python version2/app_web.py
```

Se abre `http://127.0.0.1:8765`. Elegí un video del proyecto o abrí otro archivo, mové la línea de tiempo al segundo de inicio, marcá al jugador sobre el cuadro y elegí la duración. El resultado muestra el MP4, el recorrido, el mapa de calor y las métricas. Cada corrida se guarda en una carpeta propia bajo `resultados_web/`. Los videos abiertos desde fuera del proyecto se copian allí para el análisis local. Si FFmpeg está en el `PATH`, se genera también una copia compatible con el reproductor del navegador.

Durante el procesamiento, el visor muestra el último cuadro, su tiempo original y el estado del jugador. Al finalizar, se reemplaza por el reproductor del MP4.

**Analizar otro jugador** vuelve al mismo cuadro inicial, limpia la selección y conserva el video, el intervalo y las opciones. Los resultados anteriores quedan en su carpeta.

**Nombre del jugador** es opcional y aparece en el recuadro de la vista preliminar y del video exportado. Si se deja vacío, el recuadro dice **Jugador seleccionado**. El CSV conserva el ID interno y el dorsal cuando se reconoce.

### Ventana de escritorio

Abrí la pantalla de configuración desde `TPFinal`:

```powershell
python version2/main.py --interfaz --cruces-largos
```

Elegí el video, verificá el cuadro inicial con **Ver cuadro** e indicá la duración en segundos o marcá **Hasta el final**. Elegí dónde guardar el MP4 y tocá **Elegir jugador**. El análisis empieza en el segundo indicado. El MP4 individual empieza en el cuadro donde seleccionaste al jugador.

La opción **Usar el dorsal cuando sea legible** está marcada inicialmente. Desmarcala para probar el seguimiento solo por apariencia y movimiento.

La carpeta del resultado incluye `estadisticas_individual.json` y `mapa_calor_individual.png`. El mapa de calor suaviza las posiciones observadas y muestra la permanencia relativa dentro de la corrida. El trazado dibuja una línea azul entre observaciones consecutivas y deja abiertos los huecos. La distancia, la velocidad y el tiempo por zona se calculan con posiciones observadas. El JSON indica qué parte del clip tiene coordenadas 2D válidas.

Desde `TPFinal`, con el entorno de Python del proyecto activo:

```powershell
python version2/main.py --video videorecortado2.mp4 --inicio 23 --individual --salida jugador_individual.mp4
```

La aplicación muestra un cuadro para elegir al jugador. Usá **Siguiente cuadro**
si necesitás una toma más clara. Al hacer clic en el jugador, se cierra la
ventana y se procesa el resto del tramo sin reproducción ni interacción. El MP4
empieza en el cuadro de la selección. Si no indicás `--minutos` o `--segundos`,
el proceso llega hasta el final del archivo.
Si se pierde el seleccionado, la vista busca automáticamente su reaparición.
Conserva el ID y el recorrido cuando varias observaciones coinciden en
apariencia y posición. Si quedan candidatos ambiguos, mantiene la búsqueda.
Los recuadros verdes ya tienen ID y los amarillos son detecciones pendientes
que se pueden seleccionar. Las cajas superpuestas requieren otro cuadro.

Para probar cinco minutos desde el segundo 23:

```powershell
python version2/main.py --video videorecortado2.mp4 --inicio 23 --individual --minutos 5 --salida jugador_5_minutos.mp4
```

### Decisión de identidad

1. YOLO11s detecta personas y BoT-SORT produce IDs locales. La asociación grupal ofrece las cajas iniciales. El clic fija un ID lógico individual y, si hay un recorte limpio, una referencia de apariencia.
2. El color de la camiseta y la clasificación del equipo acotan los candidatos. Se usa la mediana CIELAB de la camiseta cuando la clasificación automática no alcanza. Con EasyOCR habilitado, un dorsal confirmado y leído en el cuadro tiene prioridad si identifica a un único candidato compatible. Los votos OCR caducan al perder la pista o mezclar dos cajas.
3. Con una caja continua, se comprueba la posición compensada por el movimiento de cámara y el solape con otras personas. Los recortes limpios y consistentes pueden aportar hasta tres vistas adicionales. Los cruces, pérdidas y reapariciones interrumpen esa actualización.
4. Tras un cruce se comparan varias pistas con OSNet, HSV y los descriptores de camiseta, short, medias y zapatillas. Las pistas ajenas conservan su última posición limpia hasta 1,5 segundos durante una oclusión. Si un ID reaparece lejos de su posición y muy cerca del seleccionado, puede volver a competir. Durante los primeros 1,5 segundos de pérdida, un filtro de Kalman estima el centro y la velocidad y compensa el movimiento de cámara. La posición aporta el 62 % del puntaje y la apariencia el 38 %. OSNet es opcional en esta etapa. La predicción se distingue visualmente de una detección. Tras un corte, una salida probable o al vencer el plazo, se descartan los votos espaciales y se exige evidencia visual más fuerte. Si todavía falta la primera referencia limpia, sólo se puede retomar por movimiento la misma pista local sin competidores cercanos.
   Cada pista guarda hasta siete muestras recientes. Se compara la mediana de sus puntajes y se exige ventaja sobre el segundo candidato. Se necesitan dos votos en pérdidas breves y tres si hay una transferencia en disputa o se agotó la confianza. En búsquedas largas se exigen cuatro votos, o tres si OSNet está disponible y la ventaja sobre el segundo es de al menos 0,075. Además, dos tercios de las muestras deben ser favorables, incluida la actual. Los votos pueden ser discontinuos. Con `--sin-reid` se exige mayor similitud de color y textura. `--cruces-largos` reduce el mínimo de similitud OSNet hasta los tres segundos si se conserva el historial de movimiento.
5. Si falta evidencia, se reserva el ID y se suspende el registro de posiciones. Una desaparición junto a un borde con movimiento hacia afuera puede mostrarse como **Fuera de cámara (probable)**. El MP4, la trayectoria y el mapa se generan con las decisiones de esta pasada.
6. Si una pista nueva entra por el mismo borde en los siguientes ocho segundos y avanza hacia el interior, puede recuperar el ID con dos votos fuertes durante los primeros 0,55 segundos de la pista. Ambos requieren OSNet, similitud visual y ventaja suficiente frente a otros candidatos. Un corte descarta la referencia del borde. En `metricas.csv`, `votos_borde` y `entrada_hacia_dentro` explican esta decisión y `fuente_individual` indica `reentrada` cuando se confirma.

Durante la búsqueda, `metricas.csv` registra el ID local que encabeza la comparación (`candidato_local`), sus votos favorables (`votos_candidato`), la diferencia de puntaje con el segundo (`margen_candidato`) y la cantidad de pistas independientes conocidas (`pistas_ajenas`). Si no hay segundo candidato, el margen queda vacío. Cuando se evalúa al líder, se registran también distancia_kalman (en alturas del jugador), similitud_visual, similitud_osnet y voto_actual. La fuente kalman identifica una recuperación espacial.

### Confianza temporal de la identidad

La puntuación de 0 a 100 es una heurística. La web indica la confianza de la pista observada o estimada. Durante la búsqueda muestra los votos disponibles del candidato, separados de la confianza de la pista perdida. El módulo `identidad/confianza_temporal.py` conserva las últimas 15 comparaciones limpias y calcula por separado las medianas de apariencia y de lecturas OSNet disponibles.

| Puntos | Nivel | Comportamiento |
|---|---|---|
| 80–100 | Confirmado | Permite aprender de observaciones limpias y estables. |
| 50–79 | Incierto | Conserva el ID si la trayectoria coincide y congela la galería. |
| 20–49 | En riesgo | Exige mayor precisión espacial para continuar. |
| 0–19 | Perdido | Desactiva la continuidad directa y exige reidentificación. |

Con el mismo ID y movimiento coherente se admiten detecciones desde 0,15. Una similitud visual menor a 0,45 o una lectura OSNet menor a 0,40 penalizan la confianza. Una caída aislada resta 8 puntos, una contradicción visual sostenida resta 15 y un uniforme dudoso resta 20. Los premios y las penalizaciones son excluyentes. El octavo desacuerdo consecutivo en observaciones evaluables obliga a reidentificar. Los rivales claros y los dorsales contradictorios siguen excluidos de inmediato.

En `metricas.csv` se guardan `confianza_identidad`, `nivel_confianza`, `contradicciones`, `mediana_visual`, `mediana_osnet` y `prediccion_individual`.

### Cruces y dorsales en el modo individual

Mientras BoT-SORT conserve el ID, una oclusión parcial permite seguir la caja si su desplazamiento concuerda con Kalman y se distingue de las cajas vecinas. La galería y el recorrido quedan en pausa durante el solape. Si faltan regiones comparables, se exige mayor coincidencia geométrica. Al despejarse, la pista puede continuar sin reunir votos de recuperación. Tras una interrupción de hasta 0,30 segundos también se permite recuperar directamente el mismo ID con una caja limpia, apariencia compatible y ventaja espacial. Esta vía se desactiva ante cortes y salidas probables.

En `metricas.csv`, `fuente_individual` distingue `continuidad_parcial` y `continuidad_tras_cruce`. La predicción de Kalman se muestra hasta 0,5 segundos con un recuadro amarillo discontinuo y la etiqueta «Posición estimada». Se omite ante cortes, salidas probables, pérdida de confianza o un centro fuera de imagen. No se exporta como observación ni aporta distancia, velocidad, zonas o calor.

Durante los primeros 1,5 segundos, los cambios de ID se filtran según el desplazamiento desde la última caja y el error respecto de Kalman. El radio base crece con el tiempo y se mide en alturas del jugador. Con una dirección definida se usa una elipse orientada según el movimiento. Si ambos apoyos se proyectan sobre la cancha, se aplica además un límite de 10 m/s con 0,85 m de tolerancia. Estos valores son parámetros iniciales. Los cortes y las salidas probables desactivan esa restricción espacial.

Si la pista original sigue cerca de la predicción y mantiene una escala compatible, se conserva su posición aunque el recorte esté contaminado. Durante los primeros 0,6 segundos se espera a que se despeje. Después se pueden reunir votos de otras pistas, pero se mantiene la reserva mientras la original siga protegida y falte una comparación limpia dentro de la ventana espacial.

Al comparar las pistas limpias, cambiar de ID en un cruce cuesta 0,10 puntos frente a la pista original y exige tres votos favorables y una ventaja de 0,075 si hay un segundo candidato. El límite de 0,5 segundos sólo afecta al dibujo de la predicción. La recuperación espacial conserva su ventana de 1,5 segundos. Para cambiar de ID cercano se exige una detección de al menos 0,40, similitud OSNet de 0,62 y apariencia de 0,64. Si la pista previa todavía está protegida, se exigen 0,82 y 0,70 respectivamente. Las búsquedas largas usan 0,84 de OSNet o 0,82 en la ventana extendida. El CSV registra votos_requeridos cuando se evalúa el consenso. Sin referencia OSNet se exigen 0,76 de apariencia y dos regiones comparables. Un dorsal confirmado único y leído en el cuadro conserva prioridad entre los candidatos espacialmente compatibles. La columna `rechazos_transferencia` de `metricas.csv` indica el ID local descartado y la causa.

EasyOCR prioriza la pista original y el candidato que compite con ella. Si falla la lectura normal, se vuelve a intentar con el centro del torso y contraste local (CLAHE). Una primera lectura limpia se conserva como referencia provisional. Si otra pista repite un dorsal diferente en dos cuadros espaciados, se descarta mientras esa evidencia siga vigente. Para confirmar el dorsal se mantienen las tres lecturas coincidentes. Desde la web se puede desmarcar **Usar el dorsal cuando sea legible**. En consola se desactiva con `--sin-ocr`.

En `metricas.csv`, revisá `pista_original`, `original_protegida`, `original_limpia`, `error_original` (en alturas del jugador), `segundo_candidato`, `dorsal_inicial` y `descartados_por_dorsal` para interpretar cada cruce.

`trayectorias.csv` guarda las observaciones del seleccionado y `pistas_locales.csv` conserva todas las detecciones aptas con ID local. `metricas.csv` registra el estado de identidad y la fuente de cada asociación. El aprendizaje de equipos sigue ejecutándose cerca de `--inicio` y guarda sus centros en `uniformes.json`. El preset `--uniformes-azul-blanco` aplica la calibración específica del partido original.

```powershell
python version2/main.py --video videorecortado2.mp4 --inicio 23 --individual --segundos 20 --verificar-dorsales --salida jugador_20s.mp4
```

- Para `videorecortado2.mp4` se cargan automáticamente referencias del tramo
  anotado y se ignora la gráfica inferior del marcador. El resto del video sigue
  disponible para selección y tracking.
- Para otro video se puede proporcionar `--calibracion archivo.json`, con una
  lista `referencias` de objetos con `segundo`, `sector` y cuatro `puntos`.
  Los puntos son pares normalizados entre 0 y 1, en orden arriba izquierda,
  arriba derecha, abajo derecha, abajo izquierda. Los sectores admitidos son
  `completa`, `izquierda`, `derecha`, `pintura izquierda` y `pintura derecha`.
  Para una toma fija agregá `--camara-fija`. Si hay gráfica, indicá el
  porcentaje inferior que ocupa con `--excluir-franja-inferior`.
- La vista indica cuándo falta calibración, el apoyo está tapado o queda fuera
  de la región respaldada por marcas. Cerca del borde de esa región puede
  mostrar una estimación local del apoyo si sigue dentro de la zona física
  calibrada.
- El MP4 muestra la escena en gris, el jugador elegido en color y el mapa
  cuando hay observaciones proyectadas. En la carpeta con el mismo nombre
  del MP4 se guarda `recorrido_individual.png` y los CSV de diagnóstico. El mapa
  acumula observaciones desde la selección y la calibración. Los tramos se
  interrumpen cuando la identidad, la posición o la geometría quedan en duda.

La proyección estima el apoyo a partir del centro inferior de la caja de detección.

## Archivos versionados

El repositorio incluye los módulos de ejecución, la interfaz, la configuración, el modelo OSNet y la documentación de arquitectura. Los videos, los resultados generados y los materiales de evaluación y defensa se mantienen localmente.
