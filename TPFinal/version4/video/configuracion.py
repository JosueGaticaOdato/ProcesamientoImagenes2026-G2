"""Rutas y parámetros del detector y las señales visuales."""

from pathlib import Path

VERSION = Path(__file__).resolve().parents[1]
MODELO_YOLO = VERSION / 'yolo11s.pt'
MODELO_SEGMENTACION = VERSION / 'modelos' / 'yolo11s-seg.pt'
TRACKER = VERSION / 'botsort_jugadores.yaml'
YOLO_IMGSZ = 640
CONFIANZA_TRACKING = .10
INTERVALO_REID = 10
INTERVALO_OCR = 30
MAX_OCR_POR_TURNO = 2
