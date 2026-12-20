# Revisión del 7 blanco en video_recortado.mp4

Las capturas usan el cuadro original de 1920 × 1080 y amplían la caja en un panel lateral. La ampliación conserva el aspecto del recorte. Los tiempos corresponden al video original, a 30 FPS. Los números 87, 106, 181 y 312 son identificadores locales de pista.

La comparación principal usa las corridas `3c93b27a` (referencia), `464cea73` (confusión en la zona roja) y `36ee04ec` (corrida posterior del mismo jugador). Las tres comienzan a los 32 s con clics cercanos sobre el 7 blanco. La comparación se limita a los intervalos comunes.

| Tiempo original | Observación | Evidencia |
|---|---|---|
| 32,00 s | Selección inicial del 7 blanco. | [Cuadro y recorte](01_seleccion.jpg) |
| 34,90–36,07 s | Primera pérdida breve. La referencia y la corrida con confusión recuperan la pista 87 a los 36,07 s. | [Recuperación](02_recuperacion_breve.jpg) |
| 39,33 s | Última caja de la pista 106 antes de salir por el borde derecho. | [Salida](03_salida_borde.jpg) |
| 43,37 s | Primera detección de la pista 181 al volver por el borde derecho. La referencia la acepta a los 43,67 s. Las otras dos corridas la aceptan a los 47,33 s. | [Reentrada](04_reentrada.jpg) |
| 49,47 s | Las dos corridas posteriores rechazan la pista 181 por sospecha de intercambio pese a que la detección sigue en su sitio. | [Bloqueo](05_bloqueo.jpg) |
| 50,80–51,87 s | En `464cea73` la caja pasa a la 312 durante 33 cuadros. La 181 sigue detectada. | [Ambas pistas en el mismo cuadro](06_salto.jpg) |
| 79,07 s | En otro tramo del partido, el 7 vuelve a ser reconocible de espaldas en la pista 574 de la referencia. | [Dorsal visible](07_dorsal_visible.jpg) |
| 79,80 s | La corrida `ecd87d75` acepta al 7 por OCR en la pista 587, que corresponde al mismo jugador en esa corrida. | [Recuperación por dorsal](08_dorsal_recuperado.jpg) |

## Medidas de referencia

- **Demora de recuperación por el borde.** Desde la primera detección de la pista 181, la referencia tarda 9 cuadros (0,30 s). Las corridas con el bloqueo tardan 119 cuadros (3,97 s).
- **Zona roja, cuadros 524–596 de los tramos que empiezan a los 32 s.** La pista 181 está detectada en los 73 cuadros de las tres corridas. La referencia la presenta en 49. La corrida `464cea73` presenta a la 312 en 33. La corrida `36ee04ec` no presenta a ninguna de las dos. Para evaluar una corrección conviene medir juntas ambas cosas, los cuadros con el 7 y los cuadros con un sustituto.
- **Corrida más reciente.** Se excluye `d9513b75` de esta comparación porque comienza a los 38 s con el 8 azul. [Clic de esa corrida](09_ultima_seleccion.jpg)

La revisión usa las corridas existentes. La presencia de la pista 181 en los registros durante la pérdida apunta al filtro que decide si se conserva o se transfiere la identidad. Estas capturas por sí solas no miden cuánto pudo influir el color del piso en los descriptores.
