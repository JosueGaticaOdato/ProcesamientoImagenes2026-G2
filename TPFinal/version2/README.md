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
   Cada pista guarda hasta siete muestras recientes. La decisión exige que el último voto sea favorable. Con buena coincidencia visual y espacial alcanza el 50 % de votos favorables y basta uno si se conserva el ID con confianza suficiente. Un cambio de ID requiere al menos dos votos propios, aunque herede muestras de otra pista. En una búsqueda larga, una disputa o un cambio de ID con similitud OSNet ponderada inferior a 0,62 se exigen tres votos. En estos casos y en los demás sin evidencia fuerte se requieren dos tercios de votos favorables.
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

#### Recuperación cuando el jugador gira

El módulo `identidad/vistas_recientes.py` conserva hasta seis vistas del mismo ID local con OSNet calculado en cuadros distintos. Las muestras se separan al menos 0,12 s y caducan a los 2,7 s. Si cambia el ID o hay un hueco superior a 0,65 s entre muestras, empieza otra secuencia provisional. Tras al menos 0,85 s de seguimiento limpio, se guarda una copia para usar en el próximo cruce. Durante la estabilización se exige que una tercera vista respalde dos anteriores. La referencia del clic, la galería permanente y el dorsal se mantienen separados de esta memoria.

Si falla la comparación habitual durante la recuperación espacial, se buscan dos vistas anteriores compatibles entre sí. El candidato debe superar los controles de equipo, movimiento, dorsal, árbitro y compañeros. La coincidencia media con las dos vistas requiere una similitud OSNet de al menos 0,84 y evidencia de otras regiones del cuerpo. La pista necesita tres votos propios mientras algún voto por giro permanezca en la ventana. No se usa este mecanismo tras un corte, una salida probable, una pérdida prolongada o sin OSNet fresco.

En `metricas.csv`, `comparaciones_giro` registra cada comparación como `ID=apariencia_base/OSNet_base/apariencia_reciente/OSNet_reciente`. Los dos primeros valores combinan el clic y la galería permanente. `respaldo_giro` indica que todavía cuenta un voto apoyado por la memoria temporal. Los umbrales son heurísticos y requieren validación al cambiar de partido.

#### Verificación de uniforme

Tras verificar un dorsal, una lectura aislada distinta puede conservar la continuidad durante 0,20 s si el ID, el equipo y la posición siguen siendo compatibles, la caja está limpia y su IoU es de al menos 0,70. La columna `ocr_aislado` guarda esa lectura. El permiso se consume una vez, no permite recuperar pistas ni actualizar la galería y no se aplica si el número distinto ya se repitió.

Si la galería permanece congelada después de un giro, cuatro lecturas espaciadas del mismo número sobre una pista limpia y estable permiten guardar un `dorsal_reserva`. Esta señal requiere respaldo visual y de OSNet, y sólo se consulta tras una pérdida superior a 1,5 s. La recuperación exige tres lecturas nuevas en un segundo, una única pista compatible y un consenso verificado del lector. Un corte elimina el respaldo. Ni el clic ni el equipo se sustituyen con estas lecturas.

El módulo `equipos/verificacion_torso.py` guarda una referencia fija de la primera camiseta limpia. Compara el histograma HSV, la mediana CIELAB y la proporción de píxeles claros y oscuros. También contrasta el color con ambos centros de equipo cuando están disponibles. Usa el interior del torso delimitado por hombros y caderas, excluyendo píxeles compartidos con otras cajas. Sin pose fiable usa el centro de la camiseta sólo en cajas limpias.

Una contradicción fuerte excluye al rival aunque conserve el ID local, suspende la caja estimada y retira la protección de esa pista. El bloqueo termina al volver a observar un torso limpio compatible, al aceptar otra pista, al cambiar de plano o tras medio segundo sin nueva contradicción. Si una pista cercana antes clasificada como rival muestra ahora el uniforme del elegido, puede competir de nuevo por la identidad. Sigue necesitando evidencia de movimiento y apariencia y se mantienen los controles de dorsal.

En `metricas.csv` se registran `torso_original` (compatible, dudoso o rival), `fuente_torso` (pose o central), `descartados_por_torso` y `pistas_liberadas`. Los números en esas listas son IDs locales de BoT-SORT, no dorsales.

Mientras BoT-SORT conserve el ID, una oclusión parcial permite seguir la caja si su desplazamiento concuerda con Kalman y se distingue de las cajas vecinas. La galería y el recorrido quedan en pausa durante el solape. Si faltan regiones comparables, se exige mayor coincidencia geométrica. Al despejarse, la pista puede continuar sin reunir votos de recuperación. Tras una interrupción de hasta 0,30 segundos también se permite recuperar directamente el mismo ID con una caja limpia, apariencia compatible y ventaja espacial. Esta vía se desactiva ante cortes y salidas probables.

En `metricas.csv`, `fuente_individual` distingue `continuidad_parcial` y `continuidad_tras_cruce`. La predicción de Kalman se muestra hasta 0,5 segundos con un recuadro amarillo discontinuo y la etiqueta «Posición estimada». Se omite ante cortes, salidas probables, pérdida de confianza o un centro fuera de imagen. No se exporta como observación ni aporta distancia, velocidad, zonas o calor.

Durante los primeros 1,5 segundos, los cambios de ID se filtran según el desplazamiento desde la última caja y el error respecto de Kalman. El radio base crece con el tiempo y se mide en alturas del jugador. Con una dirección definida se usa una elipse orientada según el movimiento. Si ambos apoyos se proyectan sobre la cancha, se aplica además un límite de 10 m/s con 0,85 m de tolerancia. Estos valores son parámetros iniciales. Los cortes y las salidas probables desactivan esa restricción espacial.

Si la pista original sigue cerca de la predicción y mantiene una escala compatible, se conserva su posición aunque el recorte esté contaminado. Durante los primeros 0,6 segundos se espera a que se despeje. Después se pueden reunir votos de otras pistas, pero se mantiene la reserva mientras la original siga protegida y falte una comparación limpia dentro de la ventana espacial.

En un cruce disputado, cambiar de ID resta 0,10 puntos y exige una ventaja de 0,075 si hay un segundo candidato. Una similitud OSNet baja aumenta la exigencia de apariencia. Sin OSNet se requieren 0,76 de apariencia y dos regiones comparables para transferir la identidad en un cruce. En búsquedas largas sin corte ni salida probable el mínimo OSNet ponderado puede bajar gradualmente de 0,84 a 0,80. Sólo baja hasta 0,78 si también coincide un dorsal repetido con la referencia del elegido.

Cuando dos compañeros aparecen en cajas separadas y fiables durante dos cuadros distintos, `identidad/coexistencia.py` recuerda que son personas diferentes. El compañero queda excluido incluso si el OCR le asigna el dorsal buscado. El registro vence a los tres segundos, ante una ausencia de más de 0,4 segundos, un salto de posición, un nuevo clic o un corte. Durante la estabilización se suspende el aprendizaje.

En `metricas.csv`, buscá `coexistencia` en `rechazos_transferencia`. Para revisar un cambio de ID, compará `votos_candidato`, `votos_id_actual`, `votos_requeridos`, `proporcion_minima` y `osnet_ponderado`. Desde `version2`, ejecutá `python -m unittest discover -s tests` para verificar las reglas sin cargar modelos.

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

## Perfiles de equipo en el modo individual

En el aprendizaje automático, cada grupo de camisetas conserva su centro
CIELAB y su propia dispersión de luminosidad. El orden de los centros y de
los perfiles coincide. Si las muestras no permiten separar dos equipos,
se mantienen los criterios generales. El modo manual azul/blanco tampoco
necesita perfiles aprendidos.

El verificador contrasta la camiseta con el grupo del jugador y la referencia
del clic. Puede tolerar un cuadro contradictorio si mantiene la misma pista,
la posición predicha y una caja limpia, sin evidencia de otro equipo o dorsal.
Ese cuadro no alimenta la galería. Para camisetas oscuras, el segundo intento
de OCR invierte el contraste cuando el recorte también es oscuro.

La recuperación compara al elegido con compañeros vistos simultáneamente.
Con dos o más compañeros y muestras suficientes, la similitud de OSNet
puede elevar el mínimo de recuperación lejana y las medias y el calzado
pueden ganar peso si ayudan a diferenciarlos. Los perfiles se calculan
de nuevo en cada procesamiento. En `metricas.csv`, `torso_aislado` indica
que se permitió evaluar la continuidad pese a una contradicción.
`minimo_osnet_equipo` y `peso_inferior_extra` registran los ajustes al
evaluar una recuperación. Una celda vacía indica que no se calculó el ajuste.

Para el equipo blanco, el modo individual usa la mejor vista disponible y
los pesos de recuperación de la revisión `51088dd`. Cerca de la última
posición combina 62 % de posición y 38 % de evidencia visual. Sin una
trayectoria cercana, combina 77 % de OSNet y 23 % de apariencia, con un
mínimo de OSNet de 0,84 (0,82 durante la ventana de cruces largos).
Con uniformes automáticos, se activa cuando el centro LAB del equipo es
claro y neutro. Con el modo azul/blanco, se activa para el equipo blanco.
Tras una ausencia larga, cualquier jugador con dorsal aprendido puede
recuperarse sin volver a leerlo. La pista candidata necesita continuidad
de sus cajas limpias, tres votos propios de apariencia y ventaja sobre
los demás candidatos. Ese regreso queda registrado como
`apariencia_sin_dorsal`. Si vuelve por el borde de salida, avanza hacia
el interior y aporta dos vistas con alta similitud, puede confirmarse
por la vía de reentrada. Un dorsal incompatible sigue descartando al candidato.

### Recuperación cerca del borde de la cancha

Cuando ya hay un jugador elegido, se consideran detecciones limpias de
su equipo hasta un 2,5 % del ancho del video a cada lado del contorno
estimado. La franja puede admitir cajas que el filtro de piso o contorno
dejaría afuera. La identidad se confirma después con las reglas habituales
de movimiento, apariencia y dorsal.

En `metricas.csv`, `rechazos_cancha` indica qué filtro excluyó cada caja
y `candidatos_franja_cancha` registra las cajas admitidas por la franja,
con su distancia al contorno en píxeles. Una distancia negativa indica que
el apoyo estimado está fuera del contorno.

## Archivos versionados

El repositorio incluye los módulos de ejecución, la interfaz, la configuración, el modelo OSNet y la documentación de arquitectura. Los videos, los resultados generados y los materiales de evaluación y defensa se mantienen localmente.
