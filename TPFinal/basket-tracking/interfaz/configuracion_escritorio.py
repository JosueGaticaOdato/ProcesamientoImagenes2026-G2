"""Configura video, intervalo y opciones desde el escritorio. Usa Tkinter para controles y OpenCV para consultar cuadros y propiedades del video."""
from math import isfinite
from pathlib import Path

import cv2


def segundos_validos(texto):
    try:
        valor = float(texto.strip().replace(',', '.'))
    except ValueError as error:
        raise ValueError('Ingresá un número de segundos válido.') from error
    if not isfinite(valor) or valor < 0:
        raise ValueError('Los segundos deben ser un número finito mayor o igual a cero.')
    return valor


def configurar_video(video, inicio, duracion, salida, permitir_ocr=True):
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import Image, ImageTk

    raiz = tk.Tk()
    raiz.title('Análisis de video de básquet')
    contenido = ttk.Frame(raiz, padding=16)
    contenido.grid(sticky='nsew')
    raiz.columnconfigure(0, weight=1)
    contenido.columnconfigure(1, weight=1)

    entrada = tk.StringVar(value=video if Path(video).is_file() else '')
    segundo = tk.StringVar(value=str(inicio))
    duracion_s = tk.StringVar(value=str(duracion or 0))
    hasta_final = tk.BooleanVar(value=not duracion)
    destino = tk.StringVar(value=salida)
    usar_ocr = tk.BooleanVar(value=permitir_ocr)
    informacion = tk.StringVar()
    resultado = None

    def leer_inicio():
        ruta = Path(entrada.get().strip())
        if not ruta.is_file():
            raise ValueError('Elegí un archivo de video.')
        comienzo = segundos_validos(segundo.get())
        cap = cv2.VideoCapture(str(ruta))
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or not isfinite(fps) or fps <= 0:
                raise ValueError('No se pudo abrir el video.')
            total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            indice = int(comienzo * fps)
            if (total > 0 and indice >= total) or not cap.set(cv2.CAP_PROP_POS_FRAMES, indice):
                raise ValueError('El segundo inicial está fuera del video.')
            ok, cuadro = cap.read()
            if not ok:
                raise ValueError('No se puede leer el cuadro del segundo inicial.')
            informacion.set(f'Duración del video: {total / fps:.2f} s' if total > 0 else '')
            return ruta, comienzo, cuadro
        finally:
            cap.release()

    def previsualizar():
        try:
            _, _, cuadro = leer_inicio()
        except ValueError as error:
            imagen.configure(image='')
            imagen.foto = None
            informacion.set(str(error))
            return
        rgb = Image.fromarray(cv2.cvtColor(cuadro, cv2.COLOR_BGR2RGB))
        rgb.thumbnail((560, 300))
        imagen.foto = ImageTk.PhotoImage(rgb, master=raiz)
        imagen.configure(image=imagen.foto)

    def abrir():
        ruta = filedialog.askopenfilename(parent=raiz, title='Elegir video',
                                           filetypes=[('Videos', '*.mp4 *.mov *.avi *.mkv'), ('Todos', '*')])
        if ruta:
            entrada.set(ruta)
            segundo.set('0')
            destino.set(str(Path(ruta).with_name(f'{Path(ruta).stem}_seguimiento.mp4')))
            previsualizar()

    def guardar_como():
        ruta_actual = Path(destino.get())
        ruta = filedialog.asksaveasfilename(parent=raiz, title='Guardar resultado como',
                                            initialfile=ruta_actual.name, initialdir=str(ruta_actual.parent),
                                            defaultextension='.mp4', filetypes=[('Video MP4', '*.mp4')])
        if ruta:
            destino.set(ruta)

    def continuar():
        nonlocal resultado
        try:
            ruta, comienzo, _ = leer_inicio()
            procesar = 0. if hasta_final.get() else segundos_validos(duracion_s.get())
            if not hasta_final.get() and procesar == 0:
                raise ValueError('Ingresá una duración mayor a cero o elegí Hasta el final.')
            archivo = Path(destino.get().strip())
            if archivo.suffix.lower() != '.mp4' or not archivo.parent.is_dir():
                raise ValueError('Elegí una salida MP4 en una carpeta existente.')
            if archivo.resolve() == ruta.resolve():
                raise ValueError('La salida debe ser distinta del video original.')
            if archivo.exists() and not messagebox.askyesno(
                'Reemplazar resultado', f'¿Reemplazar {archivo.name}?', parent=raiz
            ):
                return
        except ValueError as error:
            messagebox.showerror('Revisá el intervalo', str(error), parent=raiz)
            return
        resultado = str(ruta), comienzo, procesar, str(archivo), usar_ocr.get()
        raiz.destroy()

    ttk.Label(contenido, text='Video').grid(row=0, column=0, sticky='w')
    ttk.Entry(contenido, textvariable=entrada, width=58).grid(row=0, column=1, sticky='ew', padx=8, pady=4)
    ttk.Button(contenido, text='Examinar…', command=abrir).grid(row=0, column=2, sticky='ew')
    ttk.Label(contenido, text='Inicio (s)').grid(row=1, column=0, sticky='w')
    ttk.Entry(contenido, textvariable=segundo).grid(row=1, column=1, sticky='w', padx=8, pady=4)
    ttk.Button(contenido, text='Ver cuadro', command=previsualizar).grid(row=1, column=2, sticky='ew')
    ttk.Label(contenido, text='Duración (s)').grid(row=2, column=0, sticky='w')
    campo_duracion = ttk.Entry(contenido, textvariable=duracion_s)
    campo_duracion.grid(row=2, column=1, sticky='w', padx=8, pady=4)

    def actualizar_duracion():
        campo_duracion.state(['disabled'] if hasta_final.get() else ['!disabled'])

    ttk.Checkbutton(contenido, text='Hasta el final', variable=hasta_final,
                    command=actualizar_duracion).grid(row=2, column=2, sticky='w')
    actualizar_duracion()
    ttk.Label(contenido, text='Guardar en').grid(row=3, column=0, sticky='w')
    ttk.Entry(contenido, textvariable=destino).grid(row=3, column=1, sticky='ew', padx=8, pady=4)
    ttk.Button(contenido, text='Cambiar…', command=guardar_como).grid(row=3, column=2, sticky='ew')
    ttk.Label(contenido, textvariable=informacion).grid(row=4, column=0, columnspan=3, sticky='w', pady=(8, 0))
    imagen = ttk.Label(contenido)
    imagen.grid(row=5, column=0, columnspan=3, pady=8)
    if permitir_ocr:
        ttk.Checkbutton(contenido, text='Usar el dorsal cuando sea legible', variable=usar_ocr).grid(
            row=6, column=0, columnspan=3, sticky='w', pady=(0, 8))
    ttk.Button(contenido, text='Cancelar', command=raiz.destroy).grid(row=7, column=1, sticky='e', padx=8)
    ttk.Button(contenido, text='Elegir jugador', command=continuar).grid(row=7, column=2, sticky='e')
    raiz.bind('<Escape>', lambda _: raiz.destroy())
    if entrada.get():
        previsualizar()
    raiz.mainloop()
    return resultado
