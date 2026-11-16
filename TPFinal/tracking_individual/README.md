# Tracking individual de un jugador

Herramienta complementaria de `version2` para elegir un ID y visualizar/exportar su recorrido durante un video de básquet.

## Requisitos

Instalar las dependencias de `../version2/requirements.txt` en el entorno Python. Se reutilizan `main.py`, YOLOv8s, ByteTrack, la asociación de identidades y los modelos locales de `version2`.

El video de entrada debe ser accesible por ruta. Para recorrer la cancha en metros, preparar una calibración JSON con cuatro puntos del piso, en orden: esquina superior izquierda, superior derecha, inferior derecha e inferior izquierda, vistos en el video. Esos cuatro puntos deben corresponder a las dimensiones de cancha indicadas (por defecto 28 x 15 m). Sin calibración, el CSV entrega coordenadas de imagen en píxeles.

## Uso

Desde esta carpeta:

```powershell
python tracking_individual.py --video "../version2/video_recortado.mp4" --inicio 23 --segundos 30 --salida jugador.mp4
```

Después del procesamiento se imprime la lista de IDs detectados. Ejecutar nuevamente con el ID elegido:

```powershell
python tracking_individual.py --video "../version2/video_recortado.mp4" --inicio 23 --segundos 30 --id 4 --salida jugador_4.mp4
```

Calibrar para obtener metros (las coordenadas del ejemplo son ilustrativas y deben sustituirse):

```json
{
  "puntos_imagen": [[100, 100], [1180, 100], [1180, 700], [100, 700]],
  "ancho_m": 28,
  "alto_m": 15
}
```

```powershell
python tracking_individual.py --video "partido.mp4" --calibracion cancha.json --id 4 --salida jugador_4.mp4
```

El seguimiento y el MP4 se producen dentro del pipeline de `version2`: YOLOv8s + ByteTrack, filtrado de cancha y duplicados, clasificación de equipos, asociación temporal, compensación de cámara y OSNet cuando está disponible. El MP4 muestra al jugador seleccionado en color dentro de un recuadro y el resto en blanco y negro. El efecto aparece en los frames donde el sistema lo asocia; durante una pérdida o primer plano no asociado, el frame queda completamente en blanco y negro. Junto al video crea `trayectoria.csv` y `recorrido.png` para ese jugador. Primero ejecute sin `--id` para listar los IDs y luego repita con el ID elegido.

Opciones: `--inicio`, `--segundos` (0 procesa hasta el final), `--id`, `--calibracion`, `--ancho-cancha`, `--alto-cancha`, `--salida`, `--sin-reid`, `--verificar-dorsales`. Las reglas de equipo y filtro de cancha de version2 están calibradas para el partido original; revise `../version2/README.md` antes de usar otro partido.

La identidad es una estimación visual. Oclusiones, cortes de cámara o jugadores parecidos pueden causar cambios de ID; revisar el video y CSV antes de interpretar el recorrido como medición definitiva.
