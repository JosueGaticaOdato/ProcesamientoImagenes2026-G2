from argparse import ArgumentParser
import cv2
from deteccion.jugadores import DetectorJugadores, posible_jugador
from equipos.aprendizaje_video import aprender_uniformes_video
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

#def command_aprender_uniformes_video(args):
#    print(f"@TODO Verbose: {args.verbose}")
#    # aprender_uniformes_video
#    cap = cv2.VideoCapture(args.video)
#    inicio = args.fps * args.start
#    fps = args.fps
#    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
#    detector = DetectorJugadores("yolo11s.pt")
#    tamano = args.imgsz
#    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
#    filtrar_jugador = posible_jugador
#    aprender_uniformes_video(cap, inicio, fps, total, detector, tamano, dispositivo, filtrar_jugador)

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
        action="store_true",
        help="Fuerza el procesamiento con CPU."
    )
    yolo_predict_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Habilita el modo verbose."
    )
    yolo_predict_parser.set_defaults(func=command_yolo_predict)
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
