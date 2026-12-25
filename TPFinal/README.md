# TPFinal: seguimiento de jugadores de básquet

Proyecto para detectar y seguir jugadores en videos de básquet. Permite analizar un jugador, un equipo o todos los jugadores, y generar videos y estadísticas del seguimiento.

[Presentacion](https://docs.google.com/presentation/d/1kUEamAsxP86Y_uUGr52oa9DaLWnkoz7AdmxLd0eN2wU/edit?usp=sharing)

## Iniciar

Desde la carpeta `TPFinal/basket-tracking`, ejecutá:

```bash
python app_web.py
```

Después abrí `http://127.0.0.1:8765` en el navegador. La instalación de dependencias y modelos está explicada en [MANUAL_USO.md](MANUAL_USO.md).

## Resultados

Los archivos de cada análisis se guardan en `TPFinal/resultados_web/`. Según el modo, pueden incluir el video procesado, tablas CSV, estadísticas e imágenes del recorrido o mapa de calor.

## Documentación

- [Manual de uso](MANUAL_USO.md): instalación y ejecución.
- [Arquitectura](ARQUITECTURA.md): componentes principales del proyecto.
- [Pipeline](PIPELINE.md): etapas del análisis de video.
