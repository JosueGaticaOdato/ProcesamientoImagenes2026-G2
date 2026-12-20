"""Compara OSNet original y ajustado con varias referencias verificadas."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from identidad.reidentificacion_osnet import Reidentificador


# Segmentos cortos cerca de lecturas repetidas. Los cuadros son relativos
# a cada corrida. El equipo 1 es el blanco en estos dos CSV.
ENTRENAMIENTO = (
    (0, '1', 12, 36, 7),
    (0, '100', 154, 168, 7), (0, '119', 215, 245, 7),
    (1, '181', 350, 380, 7), (1, '181', 460, 470, 7),
    (1, '181', 523, 535, 7),
    (1, '3', 104, 120, 8), (1, '143', 284, 302, 8),
    (1, '10', 94, 109, 14), (1, '195', 895, 909, 14),
    (1, '135', 319, 338, 2), (1, '333', 906, 917, 2),
)
VALIDACION = (
    (1, '574', 1392, 1480, 7), (1, '619', 1476, 1552, 8),
    (1, '548', 1396, 1408, 14), (1, '530', 1380, 1388, 2),
)


def recortes(cap, registros, segmentos, fps):
    imagenes, dorsales, grupos = [], [], []
    for grupo, (origen, pista, inicio, fin, dorsal) in enumerate(segmentos):
        ultimo = inicio - 4
        segundo_inicial, filas = registros[origen]
        # La selección blanca verificada del 7 figura sin voto fuerte de color
        # en pistas_locales, aunque su dorsal aparece repetidamente.
        equipos = ('1', '') if origen == 0 and pista == '1' else ('1',)
        for fila in filas:
            cuadro = int(fila['frame'])
            if (fila['id_bytetrack'] != pista or not inicio <= cuadro <= fin
                    or cuadro - ultimo < 4 or fila['solape_parcial'] != 'False'
                    or fila['equipo_observado'] not in equipos
                    or fila['dorsal_lectura'] not in ('', str(dorsal))):
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, round(segundo_inicial * fps) + cuadro)
            ok, frame = cap.read()
            if not ok:
                continue
            alto, ancho = frame.shape[:2]
            caja = [float(fila[k]) for k in ('x1', 'y1', 'x2', 'y2')]
            x1, y1, x2, y2 = np.clip(caja, 0, (ancho, alto, ancho, alto)).astype(int)
            if x2 - x1 < 20 or y2 - y1 < 64:
                continue
            imagenes.append(cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (128, 256)), cv2.COLOR_BGR2RGB))
            dorsales.append(dorsal)
            grupos.append(grupo)
            ultimo = cuadro
    if set(dorsales) != {2, 7, 8, 14}:
        raise ValueError('El conjunto no contiene muestras válidas de los cuatro dorsales.')
    imagenes = torch.from_numpy(np.stack(imagenes)).permute(0, 3, 1, 2).float() / 255
    return imagenes, torch.tensor(dorsales), torch.tensor(grupos)


@torch.no_grad()
def representar(red, imagenes):
    lotes = [F.adaptive_avg_pool2d(red.featuremaps(lote), 1).flatten(1)
             for lote in imagenes.split(8)]
    return torch.cat(lotes)


@torch.no_grad()
def evaluar(red, referencias, etiquetas, consultas, verdad, grupos=None):
    dorsales = etiquetas.unique()
    z = F.normalize(red.fc(referencias), dim=1)
    q = F.normalize(red.fc(consultas), dim=1)
    puntajes = []
    for numero in dorsales:
        del_dorsal = etiquetas == numero
        # Un promedio por tramo evita que muchos cuadros contiguos dominen
        # la galería. Cada consulta se compara con su mejor tramo.
        medias = ([z[del_dorsal].mean(0)] if grupos is None else
                  [z[del_dorsal & (grupos == g)].mean(0) for g in grupos[del_dorsal].unique()])
        galeria = F.normalize(torch.stack(medias), dim=1)
        puntajes.append((q @ galeria.T).max(dim=1).values)
    prediccion = dorsales[torch.stack(puntajes, dim=1).argmax(1)]
    return {int(n): (int(((prediccion == n) & (verdad == n)).sum()), int((verdad == n).sum()))
            for n in dorsales}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('csv_ecd87', type=Path)
    parser.add_argument('csv_3c93', type=Path)
    parser.add_argument('salida', type=Path)
    args = parser.parse_args()
    if args.salida.exists():
        parser.error('La salida ya existe. Elegí otra ruta.')
    torch.set_num_threads(3)
    torch.manual_seed(23)
    registros = []
    for ruta in (args.csv_ecd87, args.csv_3c93):
        with (ruta.parent.parent / 'proceso.log').open(encoding='utf-8-sig') as log:
            segundo_inicial = float(json.loads(log.readline())['inicio'])
        with ruta.open(newline='', encoding='utf-8-sig') as archivo:
            registros.append((segundo_inicial, list(csv.DictReader(archivo))))
    cap = cv2.VideoCapture(str(args.video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0:
            raise ValueError('No se pudo abrir el video.')
        x, y, grupos = recortes(cap, registros, ENTRENAMIENTO, fps)
        xv, yv, _ = recortes(cap, registros, VALIDACION, fps)
    finally:
        cap.release()
    reid = Reidentificador()
    red = reid.modelo
    z = representar(red, (x - reid.media) / reid.desviacion)
    zv = representar(red, (xv - reid.media) / reid.desviacion)
    print(f'{len(y)} recortes de ajuste, {len(yv)} recortes reservados', flush=True)
    print('Original (aciertos, total):', evaluar(red, z, y, zv, yv), flush=True)
    print('Original con galería:', evaluar(red, z, y, zv, yv, grupos), flush=True)

    # Ajusta sólo la capa lineal del descriptor. El extractor y las
    # estadísticas de BatchNorm se mantienen congelados.
    red.requires_grad_(False)
    capa = red.fc[0].requires_grad_(True)
    optimizador = torch.optim.AdamW(capa.parameters(), lr=1e-4, weight_decay=0.)
    original = F.normalize(red.fc(z), dim=1).detach()
    pares = (y[:, None] == y[None, :]) & (grupos[:, None] != grupos[None, :])
    distintos = y[:, None] != y[None, :]
    for _ in range(25):
        optimizador.zero_grad()
        vectores = F.normalize(red.fc(z), dim=1)
        similitudes = vectores @ vectores.T
        perdida = ((1 - similitudes[pares]).mean() + F.relu(similitudes[distintos] - .40).mean()
                   + (1 - (vectores * original).sum(1)).mean())
        perdida.backward()
        optimizador.step()
    print('Ajustado con galería:', evaluar(red, z, y, zv, yv, grupos), flush=True)
    torch.save(red.state_dict(), args.salida)


if __name__ == '__main__':
    main()
