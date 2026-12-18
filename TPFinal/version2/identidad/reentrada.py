"""Evidencia adicional para una pista nueva que entra por el borde de salida."""


def distancias(caja, dimensiones):
    """Distancia de cada extremo de la caja a los límites de la imagen."""
    alto, ancho = dimensiones
    x1, y1, x2, y2 = caja
    return (x1, ancho - x2, y1, alto - y2)


class Reentrada:
    def __init__(self, fps):
        self.fps = fps
        self.borde = None
        self.vistos = {}
        self.entradas = {}

    def registrar_salida(self, caja, dimensiones, dx, dy):
        """Elige el borde hacia el cual se estaba desplazando el jugador."""
        margen = max(4, .02 * min(dimensiones))
        velocidades = (-dx, dx, -dy, dy)
        bordes = [i for i, distancia in enumerate(distancias(caja, dimensiones))
                  if distancia <= margen and velocidades[i] > 1]
        self.borde = max(bordes, key=velocidades.__getitem__, default=None)

    def actualizar(self, detecciones, frame, dimensiones, ultimo_frame):
        # Las coordenadas son las del encuadre, sin compensar el paneo.
        self.vistos = {raw: i for raw, i in self.vistos.items() if frame - i <= 10 * self.fps}
        self.entradas = {raw: dato for raw, dato in self.entradas.items()
                         if frame - dato[0] <= max(4, round(.55 * self.fps))}
        for d in detecciones:
            raw = d['raw_id']
            if raw < 0:
                continue
            nuevo = raw not in self.vistos
            self.vistos[raw] = frame
            if not nuevo or self.borde is None or frame - ultimo_frame > 8 * self.fps:
                continue
            extremos = distancias(d['box'], dimensiones)
            if extremos[self.borde] <= .03 * min(dimensiones):
                self.entradas[raw] = (frame, extremos[self.borde])

    def hacia_dentro(self, deteccion, dimensiones):
        entrada = self.entradas.get(deteccion['raw_id'])
        if self.borde is None or entrada is None:
            return False
        caja = deteccion['box']
        avance = distancias(caja, dimensiones)[self.borde] - entrada[1]
        return avance >= max(3., .03 * (caja[3] - caja[1]))
