"""Genera mapas de calor a partir de posiciones acumuladas. Usa NumPy para operar sobre la densidad y OpenCV para suavizarla y aplicar la paleta Turbo."""
import cv2
import numpy as np


def guardar_mapa_calor(recorrido, carpeta, hay_posiciones):
    calor = recorrido.campo.copy()
    if hay_posiciones:
        suave = cv2.GaussianBlur(recorrido.densidad, (0, 0), .65 * recorrido.pixeles_por_metro)
        x1, y1 = recorrido.pixel((0, 0))
        x2, y2 = recorrido.pixel((28, 15))
        borde = np.s_[y1:y2 + 1, x1:x2 + 1]
        intensidad = np.sqrt(suave[borde] / suave[borde].max())
        colores = cv2.applyColorMap(np.uint8(intensidad * 255), cv2.COLORMAP_TURBO)
        alfa = np.clip((intensidad - .10) * 1.1, 0., .85)[:, :, None]
        calor[borde] = np.uint8(calor[borde] * (1 - alfa) + colores * alfa)
        calor = recorrido.superponer_marcas(calor)
        escala = np.tile(np.arange(256, dtype=np.uint8), (8, 1))
        calor[359:367, 330:586] = cv2.applyColorMap(escala, cv2.COLORMAP_TURBO)
        for texto, punto in (('Menor', (330, 382)), ('Mayor', (550, 382))):
            cv2.putText(calor, texto, punto, cv2.FONT_HERSHEY_SIMPLEX, .36, (220, 228, 234), 1, cv2.LINE_AA)
    titulo = 'Permanencia observada' if hay_posiciones else 'Sin posiciones calibradas'
    cv2.putText(calor, titulo, (26, 371), cv2.FONT_HERSHEY_SIMPLEX, .50, (220, 228, 234), 1, cv2.LINE_AA)
    cv2.imwrite(str(carpeta / 'mapa_calor_individual.png'), calor)
