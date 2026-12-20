# Seguimiento individual en baloncesto

La corrida de referencia empieza a los 30 s del video y dura 20 s. El primer cruce reúne a dos jugadores azules y un rival blanco. Dos detecciones azules pueden ser correctas y, aun así, el recuadro puede cambiar de persona. La comparación debe medir por separado el tiempo sobre el jugador elegido, el tiempo sobre un jugador incorrecto y el tiempo sin confirmar.

## Alternativas

| Etapa | Comparación | Decisión para esta corrección |
|---|---|---|
| Detección | [YOLO11s y YOLO26s](https://docs.ultralytics.com/compare/yolo11-vs-yolo26/) alcanzan 47,0 y 48,6 de mAP en COCO a 640 px. Esa evaluación mide detección y no resuelve qué jugador lleva cada ID. | Mantener YOLO11s para comparar la asociación sobre las mismas detecciones. Medir omisiones en cruces antes de cambiar los pesos. |
| Seguimiento | [BoT-SORT y ByteTrack](https://docs.ultralytics.com/modes/track/) aprovechan detecciones débiles. BoT-SORT también admite compensación de cámara y comparación de apariencia. | Mantener BoT-SORT con ReID automático. La memoria de compañeros complementa las pistas locales durante el paneo. |
| Reidentificación | [Torchreid](https://kaiyangzhou.github.io/deep-person-reid/MODEL_ZOO) publica OSNet x0.25, OSNet x1.0 y ResNet50. La variante x0.25 es la más pequeña de las tres. Sus resultados en otros conjuntos no predicen el desempeño entre compañeros con la misma camiseta. | Mantener OSNet x0.25 en CPU. Para evaluar x1.0, comparar recortes limpios y giros del mismo jugador contra compañeros del mismo equipo. |
| Despliegue | PyTorch permite seguir usando los pesos actuales. La [exportación a ONNX](https://docs.pytorch.org/tutorials/beginner/onnx/intro_onnx.html) permite comparar ONNX Runtime en CPU. [TensorRT](https://onnxruntime.ai/docs/execution-providers/TensorRT-ExecutionProvider.html) requiere una GPU NVIDIA compatible. | Mantener PyTorch en la máquina evaluada. Antes de migrar, comparar latencia y similitudes de los mismos recortes con el mismo preprocesamiento. |

Estas alternativas se compararon mediante documentación. Las pruebas locales usan únicamente los modelos instalados en el proyecto.

## Cómo interpretar los registros

1. Usar el tiempo relativo del clip, calculado como cuadro dividido por FPS. En esta corrida, el cuadro 92 corresponde a 3,07 s del clip y 33,07 s de la fuente.
2. Revisar en `pistas_locales.csv` si los candidatos ya estaban visibles en cajas distintas antes del cruce. Un ID local puede cambiar de persona.
3. Comparar los rechazos por `coexistencia`, el margen entre candidatos y los votos propios en `metricas.csv`. Un margen vacío indica que faltaba un segundo candidato para comparar.
4. Confirmar en el video el dorsal y la trayectoria a ambos lados del cruce. Una caja amarilla indica predicción. Las filas de `trayectorias.csv` son observaciones aceptadas, que también pueden incluir errores de identidad.
