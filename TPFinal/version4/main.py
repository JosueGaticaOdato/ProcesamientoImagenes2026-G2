"""Entrada de consola compartida con la aplicación web."""

from video.opciones import parsear_opciones


def main():
    opciones = parsear_opciones('videorecortado2.mp4', 23)
    from video.procesamiento_video import procesar_video

    procesar_video(opciones)


if __name__ == '__main__':
    main()
