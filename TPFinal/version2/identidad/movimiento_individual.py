"""Predicción del centro en píxeles, compensada por movimiento de cámara."""

import numpy as np


def rumbo_reciente(observaciones, fps):
    """Devuelve un rumbo unitario si dos pasos recientes y limpios concuerdan."""
    if len(observaciones) < 3:
        return None
    (f0, a), (f1, b), (f2, c) = list(observaciones)[-3:]
    max_hueco = max(1, round(.14 * fps))
    if not (0 < f1 - f0 <= max_hueco and 0 < f2 - f1 <= max_hueco):
        return None
    altura = max(1., float(c[3] - c[1]))
    paso_1 = ((b[:2] + b[2:]) - (a[:2] + a[2:])) * .5
    paso_2 = ((c[:2] + c[2:]) - (b[:2] + b[2:])) * .5
    norma_1, norma_2 = np.linalg.norm(paso_1), np.linalg.norm(paso_2)
    if min(norma_1, norma_2) < .008 * altura or paso_1 @ paso_2 < .25 * norma_1 * norma_2:
        return None
    avance = paso_1 + paso_2
    norma = np.linalg.norm(avance)
    if norma < max(.035, .45 * (f2 - f0) / fps) * altura:
        return None
    return avance / norma


class KalmanJugador:
    """Estado [x, y, vx, vy]. Sólo las cajas aceptadas corrigen la predicción."""

    def __init__(self, fps):
        self.dt = 1. / fps
        self.estado = None
        self.altura = 1.
        self.cov = np.eye(4)

    def predecir(self, matriz, perdido):
        if self.estado is None:
            return
        if matriz is not None:
            # La traslación de cámara afecta la posición, pero no la velocidad.
            lineal = matriz[:, :2]
            transformacion = np.kron(np.eye(2), lineal)
            self.estado = transformacion @ self.estado
            self.estado[:2] += matriz[:, 2]
            self.cov = transformacion @ self.cov @ transformacion.T
            self.altura *= np.linalg.norm(lineal[:, 1])

        dt = self.dt
        avance = np.eye(4)
        avance[:2, 2:] = np.eye(2) * dt
        if perdido:
            # Evita extrapolar una carrera en línea recta durante todo el cruce.
            avance[2:, 2:] *= np.exp(-dt / .35)
        self.estado = avance @ self.estado
        ruido = np.diag([.002, .002, 1., 1.]) * self.altura ** 2 * dt
        self.cov = avance @ self.cov @ avance.T + ruido

    def observar(self, caja, parcial=False, reiniciar=False):
        centro = (caja[:2] + caja[2:]) / 2
        alto = max(1., float(caja[3] - caja[1]))
        if reiniciar or self.estado is None:
            self.estado = np.r_[centro, 0., 0.]
            self.altura = alto
            self.cov = np.diag([.004, .004, 1., 1.]) * alto ** 2
            return

        # Una caja recortada por el tapón de otro jugador desplaza su centro.
        truncada = parcial or alto < .75 * self.altura
        ruido = np.eye(2) * (self.altura * (.22 if truncada else .05)) ** 2
        ganancia = np.linalg.solve(self.cov[:2, :2] + ruido, self.cov[:2, :]).T
        self.estado += ganancia @ (centro - self.estado[:2])
        self.cov -= ganancia @ self.cov[:2, :]
        if not truncada:
            self.altura = .85 * self.altura + .15 * alto

    def distancia(self, caja):
        """Error de predicción expresado en alturas del jugador."""
        centro = (caja[:2] + caja[2:]) / 2
        return float(np.linalg.norm(centro - self.estado[:2])) / max(1., self.altura)

    def evaluar_salto(self, ultima, caja, segundos, origen_m=None, destino_m=None, *, giro=False):
        """Filtra cambios de ID en el encuadre actual. Devuelve el motivo de rechazo."""
        if origen_m is not None and destino_m is not None:
            # Margen por la estimación de pies y por el error de calibración.
            if np.linalg.norm(destino_m - origen_m) > .85 + 10. * segundos:
                return 'metros'

        altura = max(1., self.altura)
        centro = (caja[:2] + caja[2:]) / 2
        origen = (ultima[:2] + ultima[2:]) / 2
        delta = (centro - origen) / altura
        if np.linalg.norm(delta) > .24 + 4.5 * segundos:
            return 'desplazamiento'

        # La incertidumbre crece con el tiempo. Si la dirección es fiable,
        # se tolera más error a lo largo de la carrera que transversalmente.
        radio = .15 + 1.05 * segundos
        error = (centro - self.estado[:2]) / altura
        # Tras una pantalla puede frenar o girar. Conservar ambos límites
        # físicos anteriores y admitir también un entorno circular acotado.
        if giro and np.linalg.norm(error) <= radio + min(.40, .60 * segundos):
            return None
        rumbo = (self.estado[:2] - origen) / altura
        recorrido = np.linalg.norm(rumbo)
        if recorrido < .08:
            return 'radio' if np.linalg.norm(error) > radio else None
        eje = rumbo / recorrido
        longitudinal = float(error @ eje)
        lateral = np.linalg.norm(error - longitudinal * eje)
        confianza = max(0., 1. - segundos / 1.5)
        largo = radio * (1. + .45 * confianza)
        ancho = radio * (1. - .20 * confianza)
        if (longitudinal / largo) ** 2 + (lateral / ancho) ** 2 > 1.:
            return 'direccion'
        return None
