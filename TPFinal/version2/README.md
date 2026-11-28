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
en `version2/`. Para habilitar el refinado SAM2, colocá también `sam2.1_t.pt`
en esa carpeta. Los pesos de OSNet están en `modelos/osnet_x025_msmt17.pth` y su
arquitectura y licencia en `vendor/`. EasyOCR y SigLIP pueden descargar sus modelos
al utilizarse por primera vez.

## Seguimiento individual interactivo

### Interfaz web local

Desde `TPFinal`, ejecutá:

```powershell
python version2/app_web.py
```

Se abre `http://127.0.0.1:8765`. Elegí un video del proyecto o abrí otro archivo, mové la línea de tiempo al segundo de inicio, marcá al jugador sobre el cuadro y elegí la duración. El resultado muestra el MP4, el recorrido, el mapa de calor y las métricas. Cada corrida se guarda en una carpeta propia bajo `resultados_web/`. Los videos abiertos desde fuera del proyecto se copian allí para el análisis local. Si FFmpeg está en el `PATH`, se genera también una copia compatible con el reproductor del navegador.

Durante la primera pasada, el visor muestra el último cuadro procesado, su tiempo en el original y si el jugador está visible, parcialmente tapado o sin identificar. La vista preliminar se mantiene durante el refinado y se reemplaza por el reproductor cuando las exportaciones están listas.

**Analizar otro jugador** vuelve al mismo cuadro inicial, limpia la selección y conserva el video, el intervalo y las opciones. Los resultados anteriores quedan en su carpeta.

**Nombre del jugador** es opcional y aparece en el recuadro de la vista preliminar y del video exportado. Si se deja vacío, el recuadro dice **Jugador seleccionado**. El CSV conserva el ID interno y el dorsal cuando se reconoce.

### Ventana de escritorio

Abrí la pantalla de configuración desde `TPFinal`:

```powershell
python version2/main.py --interfaz --sam2 --cruces-largos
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

Agregá `--verificar-dorsales` con EasyOCR instalado para sumar el reconocimiento
neuronal del dorsal. En modo individual, el presupuesto de OCR prioriza al
jugador elegido hasta confirmar su número y luego da preferencia a posibles
reapariciones si se pierde. Se procesa hasta un recorte cada 15 cuadros y el
número confirmado se combina con el equipo.
Al terminar, el modo individual con OCR revisa otras pistas con evidencia del
mismo dorsal y equipo. Puede completar lecturas revisando recortes del video
original. Si confirma cuadros adicionales, actualiza el MP4 y guarda las
asociaciones en `jugador_refinado.csv`.

El modo individual también guarda las cajas con Track ID en `pistas_locales.csv`,
incluidas las pendientes de identidad. Al exportar, puede recuperar cuadros de un
tramo continuo a partir de cajas confirmadas o de una reaparición verificada por
dorsal. Los cuadros aportados figuran como `continuidad_pista` en el CSV refinado,
que también guarda la caja en píxeles y la posición en metros cuando la cancha
acepta la proyección.
La herramienta `refinar_individual.py` carga automáticamente el CSV de pistas
cuando está junto a `trayectorias.csv`.

Por defecto los equipos se aprenden de recortes del video cerca de `--inicio`.
La configuración aprendida se guarda en `uniformes.json` y se reutiliza
durante el refinado. Los colores sin evidencia suficiente quedan sin equipo.
`--uniformes-azul-blanco` permite reproducir la configuración específica
de la prueba anterior.
Con OCR, el refinado también busca el dorsal en tramos del tracker local
que todavía no tienen identidad. Si confirma el número en tres cuadros
distintos, al menos uno sin solape, incorpora las cajas limpias cercanas
con el origen `dorsal_pista_local`. Una lectura parcial no suma un voto.
Cuando una redetección por dorsal coincide inequívocamente con una caja de
BoT-SORT, se extiende la observación hacia ambos lados. Esas cajas aparecen
como `continuidad_dorsal` y las zonas ambiguas conservan sus huecos.

El refinado también contrasta las cajas candidatas desde ambos extremos de un
hueco corto. Si hay compañeros cercanos con identidad confirmada en ambos
extremos, evalúa hasta cuatro identidades sin compartir una caja. Combina
movimiento, OSNet y el apoyo de la silueta SAM2 del seleccionado cuando está
disponible. La calibración combina vistas recientes del piso en un mosaico de
referencias y las descarta al cambiar de plano.

Para probar **SAM 2.1 Tiny** en los huecos del jugador, agregá `--sam2`.
Usa una observación existente como referencia y compara la silueta propagada
con OSNet. El CSV indica qué cuadros aportó SAM2. La prueba se ejecuta
después de la selección y puede tardar más en CPU.
Si el jugador se pierde y tiene dorsal confirmado, con `--verificar-dorsales`
se vuelve a buscar con YOLO. Tres lecturas compatibles del mismo equipo y
dorsal permiten reiniciar SAM2 con el mismo ID lógico.
Las lecturas de cuadros superpuestos pueden contribuir al consenso. La
máscara se reinicia usando un cuadro limpio.
Para pérdidas breves también se permite reanclar por apariencia corporal y
posición, con tres detecciones compatibles y margen frente a otros jugadores.
SAM2 compara varias vistas limpias del elegido con OSNet.
En los giros también compara medias, zapatillas y el lateral del short.
La ropa inferior solo refuerza la asociación cuando coinciden varias partes
visibles y la apariencia corporal sigue siendo compatible.
Para el movimiento, proyecta la trayectoria con hasta cinco cuadros
confiables y estima el paneo antes de comparar el recuadro nuevo.
Al confirmar el dorsal otra vez, también puede revisar hasta dos segundos
hacia atrás dentro del mismo plano. Así puede recuperar cuadros anteriores
a la lectura, aunque el número todavía no se viera.

```powershell
python version2/main.py --video videorecortado2.mp4 --inicio 23 --individual --segundos 20 --verificar-dorsales --sam2 --salida jugador_20s_sam2.mp4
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

La asociación individual compara posición, movimiento, apariencia OSNet y, si
está habilitado, consenso de dorsal. El filtro de Kalman de BoT-SORT sigue
funcionando en el tracker base. Una reaparición larga requiere evidencia visual
de una trayectoria candidata o un dorsal verificado. Uniformes y rasgos
indistinguibles pueden dejar la identidad temporalmente sin resolver. La
proyección estima el apoyo a partir del centro inferior de la caja de detección.

## Archivos versionados

El repositorio incluye los módulos de ejecución, la interfaz, la configuración, el modelo OSNet y la documentación de arquitectura. Los videos, los resultados generados y los materiales de evaluación y defensa se mantienen localmente.
