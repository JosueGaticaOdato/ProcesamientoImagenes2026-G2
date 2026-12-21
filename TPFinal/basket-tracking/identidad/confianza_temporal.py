"""Histéresis del seguimiento individual. No modifica los IDs de BoT-SORT."""

from collections import deque
from statistics import median
from configuracion import MAX_CONTRADICCIONES, MIN_APARIENCIA, MIN_OSNET, SEGUNDOS_PREDICCION


class ConfianzaTemporal:
    def __init__(self):
        self.historial = deque(maxlen=15)
        self.reiniciar(0)

    def reiniciar(self, valor=100):
        self.valor = valor
        self.contradicciones = 0
        self.historial.clear()
        self.aprender = False

    @property
    def nivel(self):
        if self.valor >= 80:
            return 'confirmado'
        if self.valor >= 50:
            return 'incierto'
        if self.valor >= 20:
            return 'en_riesgo'
        return 'perdido'

    def medianas(self):
        visuales = [a for a, _ in self.historial]
        profundas = [r for _, r in self.historial if r is not None]
        return (median(visuales) if visuales else None,
                median(profundas) if profundas else None)

    def observar(self, comparacion, limpia, uniforme_dudoso, debil):
        """Sólo se llama después de verificar ID local y geometría.

        Una contradicción tiene prioridad sobre los premios de continuidad.
        Las muestras mezcladas y las predicciones no entran en la ventana.
        """
        self.aprender = False
        if self.valor < 20:
            return False
        if not limpia:
            self.valor = min(self.valor, 79)
            return True

        if comparacion is not None and not debil and not uniforme_dudoso:
            self.historial.append((comparacion.apariencia, comparacion.reid))
        apariencia, reid = self.medianas()
        bajo = comparacion is not None and (
            comparacion.apariencia < MIN_APARIENCIA or
            (comparacion.reid is not None and comparacion.reid < MIN_OSNET))
        tendencia_baja = ((apariencia is not None and apariencia < MIN_APARIENCIA)
                          or (reid is not None and reid < MIN_OSNET))
        if uniforme_dudoso or bajo:
            self.contradicciones += 1
            penalidad = 20 if uniforme_dudoso else 15
            if bajo and not tendencia_baja and not uniforme_dudoso:
                penalidad = 8  # Caída aislada frente a una historia estable.
            self.valor = max(20, self.valor - penalidad)
            if self.contradicciones >= MAX_CONTRADICCIONES:
                self.valor = 0
                return False
        elif debil:
            self.valor = min(79, self.valor)
        else:
            self.contradicciones = 0
            # +10 mismo ID, +10 trayectoria coherente, +5 aspecto compatible.
            # Recuperar gradualmente si las observaciones anteriores eran malas.
            premio = 20 + (5 if comparacion is not None else 0)
            self.valor = min(100, self.valor + (5 if tendencia_baja else premio))
            self.aprender = self.valor >= 80 and not tendencia_baja
        return True

    def ausencia(self, cuadros, limite_cruce, invalidar):
        """La confianza de continuidad dura lo que dura la evidencia espacial."""
        self.aprender = False
        if invalidar or cuadros > limite_cruce:
            self.valor = 0
        else:
            self.valor = min(self.valor, max(20, round(80 - 60 * cuadros / limite_cruce)))
