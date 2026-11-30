"""Administra ventanas de seleccion y visualizacion individual. Usa OpenCV HighGUI para mostrar cuadros y capturar eventos del mouse, con manejo de entornos sin soporte grafico."""
import cv2


class VentanasOpenCV:
    def __init__(self, video, cancha, click):
        self.nombres = (video, cancha) if cancha else (video,)
        try:
            for nombre in self.nombres:
                cv2.namedWindow(nombre, cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback(video, click)
        except cv2.error:
            self.cerrar()
            raise

    def mostrar(self, nombre, imagen):
        cv2.imshow(nombre, imagen)

    def esperar(self, demora):
        tecla = cv2.waitKey(demora) & 0xff
        try:
            abierta = all(cv2.getWindowProperty(nombre, cv2.WND_PROP_VISIBLE) >= 1
                          for nombre in self.nombres)
        except cv2.error:
            abierta = False
        return tecla if abierta else ord('q')

    def cerrar(self):
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


class VentanasTk:
    def __init__(self, tk, video, cancha, click):
        from PIL import Image, ImageTk

        self.imagen = Image
        self.foto = ImageTk.PhotoImage
        self.raiz = tk.Tk()
        self.abierta = True
        self.tecla = -1
        try:
            self.paneles = {}
            ventanas = [(video, self.raiz)]
            if cancha:
                ventanas.append((cancha, tk.Toplevel(self.raiz)))
            for nombre, ventana in ventanas:
                ventana.title(nombre)
                ventana.resizable(False, False)
                ventana.protocol('WM_DELETE_WINDOW', self.solicitar_cierre)
                panel = tk.Label(ventana, borderwidth=0, highlightthickness=0, padx=0, pady=0)
                panel.pack()
                self.paneles[nombre] = panel
            self.raiz.bind_all('<KeyPress>', self.pulsar)
            self.paneles[video].bind(
                '<Button-1>', lambda e: click(cv2.EVENT_LBUTTONDOWN, e.x, e.y, 0, None))
        except tk.TclError:
            self.cerrar()
            raise

    def mostrar(self, nombre, bgr):
        panel = self.paneles[nombre]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        panel.foto_actual = self.foto(self.imagen.fromarray(rgb), master=panel)
        panel.configure(image=panel.foto_actual)

    def pulsar(self, evento):
        letra = evento.char.lower()
        if len(letra) == 1 and letra in ' qr':
            self.tecla = ord(letra)
            self.raiz.quit()

    def solicitar_cierre(self):
        self.abierta = False
        self.raiz.quit()

    def esperar(self, demora):
        self.tecla = -1
        alarma = self.raiz.after(demora, self.raiz.quit)
        self.raiz.mainloop()
        self.raiz.after_cancel(alarma)
        return self.tecla if self.abierta else ord('q')

    def cerrar(self):
        self.raiz.destroy()


def crear_ventanas(video, cancha, click):
    try:
        return VentanasOpenCV(video, cancha, click)
    except cv2.error:
        try:
            import tkinter as tk
        except ImportError as error:
            raise RuntimeError('OpenCV no tiene HighGUI y falta Tkinter en este Python.') from error
        try:
            ventanas = VentanasTk(tk, video, cancha, click)
        except tk.TclError as error:
            raise RuntimeError(f'OpenCV no tiene HighGUI y Tkinter no pudo abrir las ventanas: {error}') from error
        print('OpenCV sin HighGUI. Se usa Tkinter para la vista individual.')
        return ventanas
