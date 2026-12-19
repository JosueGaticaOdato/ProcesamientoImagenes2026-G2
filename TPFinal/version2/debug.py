from argparse import ArgumentParser
import cv2
from deteccion.jugadores import DetectorJugadores, posible_jugador
from equipos.aprendizaje_video import aprender_uniformes_video
import numpy as np
import torch
from ultralytics import YOLO

###
### Funciones de los comandos de prueba.
###

def command_yolo_predict(args):
    cap = cv2.VideoCapture(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.frame)
    frame = cap.read()[1]
    results = YOLO("yolo11s.pt").predict(
        frame,
        classes=[0],        # Personas.
        conf=args.conf,
        imgsz=args.imgsz,
        device="cuda" if not args.disable_gpu and torch.cuda.is_available() else "cpu",
        verbose=args.verbose
    )
    cv2.imwrite("frame.jpg", frame)
    cv2.imwrite("output.jpg", results[0].plot())

def command_aprender_uniformes(args):
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps > 0:
        print(f"Procesando a {fps} fps (obtenido con cv2).")
    else:
        fps = args.fps
        print(f"Procesando a {fps} fps (especificado con --fps).")
    results = aprender_uniformes_video(
        cap,
        args.frame_start,
        fps,
        cap.get(cv2.CAP_PROP_FRAME_COUNT),
        detector=DetectorJugadores("yolo11s.pt"),
        tamano=args.imgsz,
        dispositivo="cuda" if not args.disable_gpu and torch.cuda.is_available() else "cpu",
        filtrar_jugador=posible_jugador,
        debug=True
    )
    for i, centro in enumerate(results.centros):
        lab_np = np.array([[centro]], dtype=np.float32)
        lab_uint8 = np.clip(np.round(lab_np), 0, 255).astype(np.uint8)
        rgb = cv2.cvtColor(lab_uint8, cv2.COLOR_LAB2RGB)[0][0]
        print(f"Centro {i + 1}: {centro} (CIELAB) == {rgb.astype(int)} (RGB).")

###
### Configuración de los comandos de prueba.
###

def config():
    parser = ArgumentParser(description="Script para probar módulos del proyecto individualmente.")
    subparsers = parser.add_subparsers(title="Comandos", metavar="<command>")
    # Comando: yolo_predict.
    yolo_predict_parser = subparsers.add_parser(
        "yolo_predict",
        help="Detecta personas con YOLO en un fotograma de un video dado.",
        description="Detecta personas con YOLO en un fotograma de un video dado. Genera las salidas 'frame.jpg' y 'output.jpg'."
    )
    yolo_predict_parser.add_argument("video", help="Ruta al video a procesar.")
    yolo_predict_parser.add_argument("frame", type=int, help="Fotograma a procesar.")
    yolo_predict_parser.add_argument(
        "--conf",
        type=float,
        default=.35,
        help="Confianza requerida para aceptar las detecciones. Default: 0.35."
    )
    yolo_predict_parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Tamaño al que se escalará la imagen para el procesamiento. Valores más bajos procesan más rápido pero pierden detecciones de objetos pequeños, mientras que valores más altos detectan más objetos pero demoran más tiempo. Debe ser un múltiplo de 32. Default: 640."
    )
    yolo_predict_parser.add_argument(
        "--disable-gpu",
        dest="disable_gpu",
        action="store_true",
        help="Fuerza el procesamiento con CPU."
    )
    yolo_predict_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Habilita el modo verbose."
    )
    yolo_predict_parser.set_defaults(func=command_yolo_predict)
    # Comando: aprender_uniformes.
    aprender_uniformes_parser = subparsers.add_parser(
        "aprender_uniformes",
        help="Prueba el aprendizaje de uniformes.",
        description="Prueba el aprendizaje de uniformes. Genera las salidas 'frame_n.jpg' y 'frame_n_box_m.jpg'."
    )
    aprender_uniformes_parser.add_argument("video", help="Ruta al video a procesar.")
    aprender_uniformes_parser.add_argument(
        "frame_start",
        type=int,
        help="Fotograma en el cual iniciar el procesamiento."
    )
    aprender_uniformes_parser.add_argument(
        "--fps",
        type=float,
        default=30,
        help="FPS del video. Es útil especificarlo cuando no se pueden obtener con cv2. Default: 30."
    )
    aprender_uniformes_parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Tamaño al que se escalarán las imágenes para el procesamiento. Valores más bajos procesan más rápido pero pierden detecciones de objetos pequeños, mientras que valores más altos detectan más objetos pero demoran más tiempo. Debe ser un múltiplo de 32. Default: 640."
    )
    aprender_uniformes_parser.add_argument(
        "--disable-gpu",
        dest="disable_gpu",
        action="store_true",
        help="Fuerza el procesamiento con CPU."
    )
    aprender_uniformes_parser.set_defaults(func=command_aprender_uniformes)
    return parser

def main():
    parser = config()
    args = parser.parse_args()
    if not hasattr(args, "func"):
        parser.print_help()
        return
    args.func(args)

if __name__ == "__main__":
    main()
