# Manual de instalación y uso de TPFinal

## Requisitos

- Python 3.10 o posterior.
- Windows, macOS o Linux con espacio para el entorno, los pesos de modelos y los videos.
- Para usar GPU: PyTorch instalado con una versión compatible con CUDA y los controladores del equipo. La interfaz permite elegir GPU cuando PyTorch la detecta.
- `ffmpeg` es opcional; si está en `PATH`, la web prepara una copia del MP4 optimizada para reproducir en el navegador.

## Instalar

Abrí una terminal en `TPFinal/basket-tracking` y creá el entorno virtual:

```powershell
python -m venv .venv
```

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```


## Preparar modelos y videos

- Dejá `yolo11s.pt` en `basket-tracking/`; es el peso del detector principal.
- OSNet se carga desde `modelos/osnet_x025_msmt17.pth`. Si se desea usar pose, el código busca `modelos/yolo11s-pose.pt`.

## Iniciar la aplicación

Desde `TPFinal/basket-tracking`, iniciá la única interfaz de ejecución:

```powershell
.\.venv\Scripts\python.exe app_web.py
```

La aplicación abre `http://127.0.0.1:8765`. Para usar otro puerto:

```powershell
.\.venv\Scripts\python.exe app_web.py --puerto 9000
```

La consola debe permanecer abierta mientras se usa la página. Allí aparecen los registros del servidor y cada línea del procesamiento, además de una copia por corrida en `TPFinal/resultados_web/<id>/proceso.log`. Para cerrar, presioná `Ctrl+C`.

## Configurar y ejecutar un análisis

1. Elegí un video de la lista o usa **Abrir otro video**.
2. Indicá el segundo inicial con el campo **Inicio** o mové la línea de tiempo. El cuadro de ese instante se muestra para seleccionar al jugador.
3. Elegí qué seguir:
   - **Un jugador**: hacé clic sobre el jugador en el cuadro. Permite nombre, pose, identidad, cancha y métricas individuales.
   - **El equipo de un jugador**: seleccioná un jugador para determinar su equipo y seguirlo.
   - **Todos los jugadores**: no requiere clic.
4. Escribí la duración en segundos o marcá **Hasta el final del video**.
5. Seleccioná CPU o GPU si está disponible.
6. En modo individual podés indicar un nombre y habilitar **Usar dorsal cuando sea legible**. El OCR necesita sus dependencias/modelos.
7. Presioná el botón de seguimiento. La página muestra progreso y cuadros preliminares; la terminal muestra los logs detallados.

## Resultados

Cada corrida crea una carpeta en `TPFinal/resultados_web/`. Según el modo y las opciones puede incluir:

- `video.mp4` y, si FFmpeg está disponible, `visor.mp4`.
- `metricas.csv`, `trayectorias.csv`, `pistas_locales.csv` y `uniformes.json`.
- En modo individual: `recorrido_individual.png`, `mapa_calor_individual.png` y `estadisticas_individual.json`.
- `proceso.log` con la configuración y salida detallada del procesamiento.

La web permite reproducir o descargar el video, descargar tablas/estadísticas y guardar las imágenes de recorrido y calor cuando se generaron.

El minimapa une las posiciones del mismo jugador con una línea azul continua. Si el jugador queda oculto, la recta que une su última posición con la siguiente representa una aproximación. En el partido de prueba, el dibujo usa referencias adicionales del paneo entre los segundos 20 y 25 y excluye el rectángulo del marcador. Las métricas y el mapa de calor usan exclusivamente las posiciones aceptadas por la calibración original.

## Problemas comunes

- **No se abre el video:** verificá que el archivo tenga un formato compatible y que el servidor siga activo. La página admite MP4, MKV, MOV, AVI, WebM, M4V y TS.
- **No aparece GPU:** PyTorch no detecta CUDA; elegí CPU o instalá PyTorch y controladores compatibles con tu GPU.
- **Falta un modelo:** prepará los pesos en las rutas indicadas arriba. Los pesos YOLO/pose no se instalan automáticamente junto con `requirements.txt`..
- **Error de espacio:** liberá espacio en el disco que contiene `TPFinal/resultados_web/` y volvé a ejecutar.
- **Calibración 2D vacía:** las métricas en cancha requieren referencias válidas para ese video; el seguimiento del jugador y el MP4 pueden funcionar sin coordenadas métricas.

## Estructura útil

- `app_web.py`: entrada web.
- `web/`: interfaz HTML, CSS y JavaScript.
- `interfaz/servidor_local.py`: servidor y ejecución de trabajos.
- `video/procesamiento_video.py`: procesamiento de cuadros.
- `deteccion/`, `equipos/`, `identidad/`, `cancha/`, `analitica/`: etapas del pipeline.
- `PIPELINE.md`: diagrama y detalle técnico de las etapas.
