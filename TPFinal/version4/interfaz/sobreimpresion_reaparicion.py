"""Dibuja el estado de identidad y los candidatos sobre el video original."""

import cv2

from identidad.reaparicion_individual import MARGEN_IDENTIDAD, SIMILITUD_MINIMA, VISTAS_REAPARICION


MOTIVOS = {
    'sin_evaluar': 'Sin evaluar', 'sin_pista': 'Sin pista local', 'confianza_baja': 'Confianza baja',
    'solape': 'Solape alto', 'equipo_distinto': 'Equipo distinto', 'dorsal_distinto': 'Dorsal distinto',
    'dorsal_duplicado': 'Dorsal duplicado', 'por_dorsal': 'Dorsal confirmado', 'continuidad': 'Continuidad', 'continuidad_parcial': 'Solape leve',
    'sin_vector': 'Sin vector OSNet', 'vector_anterior': 'OSNet anterior', 'sin_referencia': 'Sin referencia',
    'similar_a_rival': 'Similar a otro jugador', 'similitud_baja': 'Similitud baja', 'candidato': 'Candidato',
    'empate': 'Candidatos empatados', 'en_racha': 'Verificando', 'reaparicion': 'Reaparicion autorizada',
    'pista_ajena': 'Pista de otro jugador', 'evidencia_debil': 'Apariencia insuficiente',
    'corte_camara': 'Geometria de otro plano', 'fuera_de_memoria': 'Fuera de memoria',
    'reid_incompatible': 'OSNet incompatible', 'piernas_distintas': 'Perfil de piernas distinto',
    'distancia': 'Fuera de posicion', 'costo_alto': 'Costo alto',
    'asociacion_ambigua': 'Asignacion ambigua', 'costo_aceptado': 'Costo aceptado',
    'continuidad_ambigua': 'Caja sin continuidad clara',
    'primer_plano': 'Primer plano', 'duplicada': 'Duplicada', 'filtro_jugador': 'Filtro cancha/caja',
    'sin_camiseta': 'Sin recorte',
}


def registro_cuadro(seguimiento, resultado, tramo, indice, plano, cajas, descartes, osnet):
    reaparicion = seguimiento.reaparicion
    traza = reaparicion.traza
    jugador = resultado.vista.seleccionado()
    ultimo = traza.ultimo_frame
    return dict(
        frame=indice, segundo_video=tramo.segundo(indice), id_elegido=resultado.id_seleccionado,
        fase=traza.fase, segundos_sin_ver=(indice - ultimo) / tramo.fps if ultimo is not None else None,
        pista_autorizada=reaparicion.raw_autorizado, pista_confirmada=jugador['raw_id'] if jugador else None,
        solape_parcial=bool(jugador and jugador.get('ocluido')),
        identidad_en_pausa=resultado.identidad_en_pausa, osnet_activo=osnet, yolo=len(cajas.ids),
        corte=plano.corte or plano.cambio, primer_plano=plano.cercano,
        candidatos=list(traza.candidatos.values()),
        descartes=[dict(pista=int(raw), caja=[float(v) for v in box], confianza=float(confianza),
                        motivo=descartes[raw])
                   for raw, box, confianza in zip(cajas.ids, cajas.coordenadas, cajas.confianzas)
                   if raw in descartes],
    )


def dibujar_depuracion(frame, registro):
    """Destaca hasta cuatro candidatos y explica el resultado de la asociación."""
    imagen = frame.copy()
    h, w = imagen.shape[:2]
    escala = min(.94, max(.36, w / 1550))
    intervalo = round(25 * escala + 8)
    confirmada, autorizada = registro['pista_confirmada'], registro['pista_autorizada']
    candidatos = sorted(registro['candidatos'], key=lambda d: (
        d['pista'] == confirmada, d['pista'] == autorizada, d['similitud'] is not None,
        d['similitud'] if d['similitud'] is not None else d['confianza']), reverse=True)[:4]
    destacadas = {c['pista'] for c in candidatos}
    descartadas = {d['pista'] for d in registro['descartes']}
    for d in registro['candidatos'] + registro['descartes']:
        if d['pista'] in destacadas:
            continue
        x1, y1, x2, y2 = (round(p) for p in d['caja'])
        gris = (175, 175, 175)
        cv2.rectangle(imagen, (x1, y1), (x2, y2), gris, 1, cv2.LINE_AA)
        estado = f"T{d['pista']}"
        if d['pista'] in descartadas or d['motivo'] in ('solape', 'equipo_distinto', 'dorsal_distinto', 'sin_pista'):
            estado += ' ' + MOTIVOS[d['motivo']]
        etiqueta(imagen, estado, x1, max(intervalo, y1 - 5), gris, escala * .77)

    filas = []
    for c in candidatos:
        raw = c['pista']
        color = ((95, 230, 135) if raw == confirmada else (255, 215, 60) if raw == autorizada
                 else (50, 195, 255) if c['similitud'] is not None else (175, 175, 175))
        x1, y1, x2, y2 = (round(p) for p in c['caja'])
        cv2.rectangle(imagen, (x1, y1), (x2, y2), color, max(1, round(3 * escala)), cv2.LINE_AA)
        etiqueta(imagen, f"T{raw}", x1, max(intervalo, y1 - 5), color, escala)
        motivo = c.get('asociacion') or c['motivo']
        estado = ('Marcado con solape' if registro['solape_parcial'] else 'Marcado') if raw == confirmada else MOTIVOS[motivo]
        if c.get('vistas') is not None:
            estado += f" {min(c['vistas'], VISTAS_REAPARICION)}/{VISTAS_REAPARICION}"
        if c.get('evaluada_en_galeria') and c.get('costo_galeria') is None:
            estado = 'Galeria rechazo'
        elif c.get('costo') is not None and raw != confirmada:
            estado += f" ({c['costo']:.2f})"
        evidencia = (f"IoU {puntaje(c['iou_previo'])}  Rival {puntaje(c['iou_rival'])}"
                     if 'iou_previo' in c else f"OS {puntaje(c['similitud'])}  Rival {puntaje(c['rival'])}")
        filas.append((f"T{raw}  {estado}  |  {evidencia}", color))

    perdido = registro['identidad_en_pausa']
    estado = 'BUSCANDO' if perdido else 'VISIBLE' if confirmada is not None else 'SELECCION'
    if perdido and autorizada is not None:
        estado = 'AUTORIZADO SIN ASIGNAR'
    tiempo = f"{registro['segundo_video']:.2f} s"
    espera = registro['segundos_sin_ver']
    if perdido and espera is not None:
        estado += f' ({espera:.1f}s)'
    contexto = '  |  Primer plano' if registro['primer_plano'] else '  |  Corte' if registro['corte'] else ''
    texto = [
        (f"ID {registro['id_elegido']}  |  {estado}  |  {tiempo}", (240, 240, 240)),
        (f"YOLO {registro['yolo']} / Evaluadas {len(registro['candidatos'])}{contexto}", (220, 220, 220)),
        (f"OSNet {'activo' if registro['osnet_activo'] else 'desactivado'}  |  Minimo "
         f"{SIMILITUD_MINIMA:.2f} | Margen {MARGEN_IDENTIDAD:.2f}", (220, 220, 220)),
    ] + filas
    ancho = min(w, max(cv2.getTextSize(linea, cv2.FONT_HERSHEY_SIMPLEX, escala, 1)[0][0]
                       for linea, _ in texto) + 28)
    y = max(0, h - (len(texto) * intervalo + 10))
    cv2.rectangle(imagen, (0, y), (ancho, h), (22, 23, 26), -1)
    for i, (linea, color) in enumerate(texto):
        cv2.putText(imagen, linea, (8, y + (i + 1) * intervalo), cv2.FONT_HERSHEY_SIMPLEX,
                    escala, color, max(1, round(escala * 1.6)), cv2.LINE_AA)
    return imagen


def etiqueta(imagen, texto, x, y, color, escala):
    ancho, _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)[0]
    x = max(0, min(x, imagen.shape[1] - ancho - 3))
    cv2.putText(imagen, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(imagen, texto, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2, cv2.LINE_AA)


def puntaje(valor):
    return '-' if valor is None else f'{valor:.2f}'
