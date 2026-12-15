"""Resume distancia, velocidad, tiempo observado y permanencia por zonas. Usa NumPy para recorrer la ocupacion de cancha y produce datos serializables en JSON."""
import numpy as np


def resumir_movimiento(recorrido, cuadros_video):
    tiempo = recorrido.intervalos_medidos / recorrido.fps
    zonas = []
    for y, x in np.argwhere(recorrido.ocupacion):
        zonas.append(dict(x_m=int(x) * recorrido.lado_zona_m, y_m=int(y) * recorrido.lado_zona_m,
                          permanencia_s=round(int(recorrido.ocupacion[y, x]) / recorrido.fps, 3)))
    estadisticas = dict(
        cuadros_video=cuadros_video, cuadros_con_posicion_2d=recorrido.cuadros_con_posicion,
        cobertura_2d=round(recorrido.cuadros_con_posicion / cuadros_video, 4) if cuadros_video else 0,
        tiempo_observado_s=round(recorrido.cuadros_con_posicion / recorrido.fps, 3),
        tiempo_con_movimiento_medible_s=round(tiempo, 3),
        distancia_aproximada_m=round(recorrido.distancia_m, 3) if tiempo else None,
        velocidad_media_aproximada_m_s=round(recorrido.distancia_m / tiempo, 3) if tiempo else None,
        lado_zona_m=recorrido.lado_zona_m, permanencia_por_zona=zonas,
    )
    return estadisticas
