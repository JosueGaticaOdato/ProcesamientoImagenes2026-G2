const $ = (id) => document.getElementById(id);
const estado = { cuadro: null, origen: null, punto: null, modo: 'cuadro', tipoAnalisis: 'individual',
  ultimoModo: 'individual', ocupado: false, cargando: false, peticion: 0,
  visorNormal: null, visorDepuracion: null, mostrandoDepuracion: false };
const numerico = new Intl.NumberFormat('es-AR', { maximumFractionDigits: 2 });

function aviso(mensaje, error = false) {
  $('estado').textContent = mensaje;
  $('estado').dataset.error = String(error);
}

async function pedir(url, opciones) {
  const respuesta = await fetch(url, opciones);
  if (!respuesta.ok) {
    let mensaje = 'No se pudo completar la operación.';
    if (respuesta.headers.get('Content-Type')?.includes('application/json')) {
      mensaje = (await respuesta.json()).error || mensaje;
    }
    throw new Error(mensaje);
  }
  return respuesta;
}

function formatoTiempo(segundo) {
  const minutos = String(Math.floor(segundo / 60)).padStart(2, '0');
  return minutos + ':' + (segundo % 60).toFixed(2).padStart(5, '0');
}

function modo(mostrar) {
  estado.modo = mostrar;
  $('cuadro').hidden = mostrar !== 'cuadro' || !estado.cuadro;
  $('original').hidden = mostrar !== 'original';
  $('procesado').hidden = mostrar !== 'procesado';
  $('avance-imagen').hidden = mostrar !== 'seguimiento';
  $('avance-visor').hidden = mostrar !== 'seguimiento';
  $('visor-vacio').hidden = mostrar !== 'cuadro' || Boolean(estado.cuadro);
  $('modo-visor').textContent = mostrar === 'cuadro' ? 'Reproducir original' : 'Volver al cuadro inicial';
  $('visor-titulo').textContent = mostrar === 'procesado'
    ? (estado.mostrandoDepuracion ? 'Diagnóstico visual' : 'Video procesado')
    : mostrar === 'seguimiento' ? 'Seguimiento preliminar' : 'Vista del partido';
  $('modo-visor').disabled = mostrar === 'seguimiento' || !estado.cuadro;
  $('transporte').hidden = mostrar === 'procesado' || mostrar === 'seguimiento';
  if (mostrar !== 'original') $('original').pause();
  if (mostrar !== 'procesado') $('procesado').pause();
  $('indicar').textContent = mostrar === 'cuadro'
    ? indicacionSeleccion()
    : (mostrar === 'original' ? 'Pausá para usar ese instante como inicio del análisis.'
      : mostrar === 'seguimiento' ? 'La vista se actualiza mientras avanza el análisis.'
      : 'El video muestra el tramo analizado.');
}

function indicacionSeleccion() {
  if (estado.tipoAnalisis === 'todos') return 'Se seguirán todos los jugadores; no hace falta seleccionar a nadie.';
  if (estado.tipoAnalisis === 'equipo') return estado.punto
    ? 'Jugador marcado. Se seguirá a todo su equipo.'
    : 'Hacé clic en un jugador; se seguirá a todo su equipo.';
  return estado.punto ? 'Jugador marcado. Podés iniciar el análisis.'
    : 'Hacé clic sobre el jugador en el cuadro inicial.';
}

function actualizarModoAnalisis() {
  estado.tipoAnalisis = document.querySelector('input[name="modo-seguimiento"]:checked').value;
  if (estado.tipoAnalisis === 'todos') {
    estado.punto = null;
    $('marca-jugador').hidden = true;
  }
  $('nombre-jugador-contenedor').hidden = estado.tipoAnalisis !== 'individual';
  $('opciones-cancha').hidden = estado.tipoAnalisis !== 'individual';
  $('analizar-texto').textContent = ({
    individual: 'Seguir jugador', equipo: 'Seguir equipo', todos: 'Seguir todos',
  })[estado.tipoAnalisis];
  modo(estado.modo);
  actualizarBoton();
}

function actualizarBoton() {
  const requiereSeleccion = estado.tipoAnalisis !== 'todos';
  $('analizar').disabled = estado.ocupado || estado.cargando || !estado.origen
    || (requiereSeleccion && !estado.punto);
  $('otro-jugador').hidden = $('resultados').hidden;
  $('otro-jugador').disabled = estado.ocupado;
}

function quitarPunto() {
  estado.punto = null;
  $('marca-jugador').hidden = true;
  actualizarBoton();
}

async function cargarCuadro() {
  clearTimeout(temporizador);
  const id = $('videos').value;
  const inicio = Number($('inicio').value);
  const peticion = ++estado.peticion;
  estado.origen = null;
  quitarPunto();
  estado.cargando = Boolean(id) && Number.isFinite(inicio) && inicio >= 0;
  if (!estado.cargando) {
    if (estado.cuadro) URL.revokeObjectURL(estado.cuadro);
    estado.cuadro = null;
    $('modo-visor').disabled = true;
    modo('cuadro');
    return;
  }
  try {
    const r = await pedir('/api/cuadro?' + new URLSearchParams({ id, segundo: inicio }));
    const blob = await r.blob();
    if (peticion !== estado.peticion) return;
    const url = URL.createObjectURL(blob);
    const imagen = new Image();
    imagen.src = url;
    try {
      await imagen.decode();
    } catch (error) {
      URL.revokeObjectURL(url);
      throw error;
    }
    if (peticion !== estado.peticion) {
      URL.revokeObjectURL(url);
      return;
    }
    if (estado.cuadro) URL.revokeObjectURL(estado.cuadro);
    estado.cuadro = url;
    $('previa').src = estado.cuadro;
    estado.origen = { id, inicio };
    const total = Number(r.headers.get('X-Duracion'));
    $('linea').disabled = total <= 0;
    $('linea').max = Math.max(0, total - 0.01);
    $('linea').value = inicio;
    $('tiempo').textContent = formatoTiempo(inicio);
    $('total').textContent = formatoTiempo(total);
    $('modo-visor').disabled = false;
    modo('cuadro');
    if (!estado.ocupado) aviso('');
  } catch (error) {
    if (peticion !== estado.peticion) return;
    if (estado.cuadro) URL.revokeObjectURL(estado.cuadro);
    estado.cuadro = null;
    $('modo-visor').disabled = true;
    modo('cuadro');
    aviso(error.message, true);
  } finally {
    if (peticion === estado.peticion) estado.cargando = false;
    if (peticion === estado.peticion) actualizarBoton();
  }
}

function elegirVideo(inicio = 0) {
  $('inicio').value = inicio;
  const id = $('videos').value;
  $('archivo-visible').textContent = id ? $('videos').selectedOptions[0].text : '';
  $('original').src = id ? '/video/' + id : '';
  return cargarCuadro();
}

function agregarVideo(video) {
  $('videos').add(new Option(video.nombre, video.id));
}

async function iniciar() {
  try {
    const videos = await (await pedir('/api/videos')).json();
    $('videos').replaceChildren(new Option('Elegí un video', ''));
    videos.forEach(agregarVideo);
    if (videos.length) {
      const parametros = new URLSearchParams(location.search);
      const video = videos.find((v) => v.nombre === parametros.get('video'));
      $('videos').value = (video || videos[0]).id;
      const inicio = Number(parametros.get('inicio'));
      const duracion = Number(parametros.get('duracion'));
      if (video && duracion > 0 && Number.isFinite(duracion)) $('duracion').value = duracion;
      if (video && parametros.has('ocr')) $('ocr').checked = parametros.get('ocr') === '1';
      await elegirVideo(video && Number.isFinite(inicio) && inicio >= 0 ? inicio : 0);
      const x = Number(parametros.get('x'));
      const y = Number(parametros.get('y'));
      if (video && parametros.has('x') && parametros.has('y') && x >= 0 && x < 1 && y >= 0 && y < 1) {
        seleccionar(x, y);
      }
    }
  } catch (error) {
    aviso(error.message, true);
  }
}

function seleccionar(x, y) {
  if (estado.tipoAnalisis === 'todos' || !estado.origen || estado.ocupado || estado.cargando) return;
  estado.punto = [x, y].map((v) => Math.max(0, Math.min(0.9999, v)));
  $('marca-jugador').style.left = estado.punto[0] * 100 + '%';
  $('marca-jugador').style.top = estado.punto[1] * 100 + '%';
  $('marca-jugador').hidden = false;
  modo('cuadro');
  $('indicar').textContent = indicacionSeleccion();
  aviso('');
  actualizarBoton();
}

function bloquear(ocupado) {
  estado.ocupado = ocupado;
  for (const id of ['videos', 'carga', 'inicio', 'hasta-final', 'nombre-jugador', 'ocr',
    'osnet', 'azul-blanco', 'camara-fija', 'calibracion', 'depurar-reaparicion']) $(id).disabled = ocupado;
  document.querySelectorAll('input[name="modo-seguimiento"]').forEach((radio) => { radio.disabled = ocupado; });
  $('duracion').disabled = ocupado || $('hasta-final').checked;
  $('linea').disabled = ocupado || Number($('linea').max) <= 0;
  actualizarBoton();
}

function enlace(id, url) {
  $(id).hidden = !url;
  if (url) $(id).href = url;
}

async function mostrarResultados(trabajo) {
  const archivos = trabajo.archivos;
  const tipo = estado.ultimoModo;
  $('resultados').hidden = false;
  $('resultados-titulo').textContent = ({
    individual: 'Resultado del jugador', equipo: 'Resultado del equipo', todos: 'Resultado de todos los jugadores',
  })[tipo];
  $('metricas').hidden = tipo !== 'individual';
  $('descargar-csv').textContent = tipo === 'equipo' ? 'Descargar seguimiento del equipo CSV'
    : tipo === 'todos' ? 'Descargar seguimiento de todos CSV' : 'Descargar seguimiento CSV';
  enlace('descargar-video', archivos['video.mp4']);
  enlace('descargar-csv', archivos['jugador_refinado.csv'] || archivos['trayectorias.csv']);
  enlace('descargar-estadisticas', archivos['estadisticas_individual.json'] || archivos['resumen_tracking.json']);
  enlace('descargar-pistas', archivos['pistas_locales.csv']);
  enlace('descargar-diagnostico', archivos['diagnostico.json']);
  enlace('descargar-depuracion', archivos['video_depuracion.mp4']);
  enlace('descargar-reaparicion', archivos['reaparicion.jsonl']);
  $('carpeta').textContent = trabajo.carpeta;
  for (const [id, nombre] of [['recorrido', 'recorrido_individual.png'], ['calor', 'mapa_calor_individual.png']]) {
    $(id).hidden = !archivos[nombre];
    if (archivos[nombre]) {
      $(id).querySelector('img').src = archivos[nombre];
      $(id).querySelector('a').href = archivos[nombre];
    }
  }
  estado.visorNormal = archivos['visor.mp4'] || archivos['video.mp4'];
  estado.visorDepuracion = archivos['visor_depuracion.mp4'] || archivos['video_depuracion.mp4'];
  $('alternar-depuracion').hidden = !estado.visorDepuracion;
  if (estado.visorNormal) mostrarVideoProcesado(Boolean(estado.visorDepuracion));
  const contenedor = $('metricas');
  contenedor.replaceChildren();
  if (!archivos['estadisticas_individual.json']) return;
  const datos = await (await pedir(archivos['estadisticas_individual.json'])).json();
  const medidas = [
    ['Cobertura en cancha', datos.cuadros_video ? numerico.format(datos.cobertura_2d * 100) + ' %' : '—'],
    ['Distancia observada', datos.distancia_aproximada_m == null ? '—' : numerico.format(datos.distancia_aproximada_m) + ' m'],
    ['Velocidad media', datos.velocidad_media_aproximada_m_s == null ? '—' : numerico.format(datos.velocidad_media_aproximada_m_s) + ' m/s'],
  ];
  for (const [nombre, valor] of medidas) {
    const tarjeta = document.createElement('article');
    tarjeta.className = 'tarjeta metrica';
    const titulo = document.createElement('span');
    const numero = document.createElement('strong');
    titulo.textContent = nombre;
    numero.textContent = valor;
    tarjeta.append(titulo, numero);
    contenedor.append(tarjeta);
  }
}

function mostrarVideoProcesado(depuracion, segundo = 0) {
  const origen = depuracion ? estado.visorDepuracion : estado.visorNormal;
  const reproductor = $('procesado');
  estado.mostrandoDepuracion = depuracion;
  $('alternar-depuracion').textContent = depuracion ? 'Ver video normal' : 'Ver diagnóstico visual';
  reproductor.onloadedmetadata = () => {
    reproductor.currentTime = Math.min(segundo, reproductor.duration || segundo);
  };
  reproductor.src = origen;
  modo('procesado');
}

$('alternar-depuracion').addEventListener('click', () =>
  mostrarVideoProcesado(!estado.mostrandoDepuracion, $('procesado').currentTime));

function mostrarPrevia(previa) {
  $('avance-imagen').src = 'data:image/jpeg;base64,' + previa.jpeg;
  $('estado-pista').textContent = previa.estado;
  $('estado-pista').dataset.visible = String(previa.estado === 'Jugador visible');
  $('tiempo-seguimiento').textContent = formatoTiempo(previa.segundo);
  $('cuadros-seguimiento').textContent = previa.total
    ? `Cuadro ${previa.frame + 1} de ${previa.total}` : `Cuadro ${previa.frame + 1}`;
  modo('seguimiento');
}

$('videos').addEventListener('change', () => elegirVideo());
$('modos-seguimiento').addEventListener('change', actualizarModoAnalisis);
$('inicio').addEventListener('change', cargarCuadro);
$('hasta-final').addEventListener('change', () => { $('duracion').disabled = $('hasta-final').checked; });
let temporizador;
$('linea').addEventListener('input', () => {
  $('inicio').value = $('linea').value;
  $('tiempo').textContent = formatoTiempo(Number($('inicio').value));
  quitarPunto();
  estado.origen = null;
  clearTimeout(temporizador);
  temporizador = setTimeout(cargarCuadro, 150);
});
$('previa').addEventListener('click', (e) => {
  const rect = $('previa').getBoundingClientRect();
  seleccionar((e.clientX - rect.left) / rect.width, (e.clientY - rect.top) / rect.height);
});
$('previa').addEventListener('keydown', (e) => {
  if (!['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Enter', ' '].includes(e.key)) return;
  e.preventDefault();
  const [x, y] = estado.punto || [.5, .5];
  seleccionar(x + .025 * (Number(e.key === 'ArrowRight') - Number(e.key === 'ArrowLeft')),
    y + .025 * (Number(e.key === 'ArrowDown') - Number(e.key === 'ArrowUp')));
});
$('modo-visor').addEventListener('click', () => {
  if (estado.modo === 'cuadro') {
    modo('original');
    $('original').currentTime = Number($('inicio').value);
    $('original').play().catch(() => aviso('Si el navegador no reproduce este formato, usá la vista por cuadros.'));
  } else {
    modo('cuadro');
  }
});
$('original').addEventListener('pause', () => {
  if (estado.modo === 'original' && !estado.ocupado) {
    $('inicio').value = $('original').currentTime.toFixed(3);
    cargarCuadro();
  }
});
$('procesado').addEventListener('error', () => {
  if (estado.modo !== 'procesado') return;
  aviso(estado.mostrandoDepuracion
    ? 'Este formato no se puede reproducir acá. Usá Descargar video de diagnóstico.'
    : 'Este formato no se puede reproducir acá. Usá Descargar MP4.');
});
document.querySelector('label[for="carga"]').addEventListener('keydown', (e) => {
  if (e.key === 'Enter' || e.key === ' ') {
    e.preventDefault();
    $('carga').click();
  }
});
$('carga').addEventListener('change', async () => {
  const video = $('carga').files[0];
  if (!video) return;
  bloquear(true);
  aviso('Copiando el video a la carpeta local…');
  try {
    const r = await pedir('/api/subir?' + new URLSearchParams({ nombre: video.name }), {
      method: 'POST', headers: { 'Content-Type': 'application/octet-stream' }, body: video,
    });
    const datos = await r.json();
    agregarVideo(datos);
    $('videos').value = datos.id;
    bloquear(false);
    elegirVideo();
  } catch (error) {
    aviso(error.message, true);
  } finally {
    $('carga').value = '';
    bloquear(false);
  }
});
$('otro-jugador').addEventListener('click', () => {
  if (estado.ocupado) return;
  $('resultados').hidden = true;
  $('nombre-jugador').value = '';
  modo('cuadro');
  $('procesado').removeAttribute('src');
  $('procesado').load();
  quitarPunto();
  aviso('');
  $('previa').focus();
});
$('formulario').addEventListener('submit', async (e) => {
  e.preventDefault();
  if (estado.ocupado) return;
  if (estado.cargando) {
    aviso('Esperá a que cargue el cuadro inicial.');
    return;
  }
  if (!estado.origen || estado.origen.id !== $('videos').value
      || estado.origen.inicio !== Number($('inicio').value)) {
    aviso('Elegí un video y un segundo inicial válido.', true);
    return;
  }
  if (estado.tipoAnalisis !== 'todos' && !estado.punto) {
    aviso('Hacé clic en el jugador dentro del cuadro inicial.');
    modo('cuadro');
    $('previa').focus();
    return;
  }
  bloquear(true);
  $('avance').hidden = false;
  $('avance').value = 0;
  $('resultados').hidden = true;
  aviso('Iniciando el análisis…');
  try {
    estado.ultimoModo = estado.tipoAnalisis;
    const individual = estado.tipoAnalisis === 'individual';
    const archivoCalibracion = individual ? $('calibracion').files[0] : null;
    let calibracion = null;
    if (archivoCalibracion) {
      if (archivoCalibracion.size > 60000) throw new Error('La calibración puede ocupar hasta 60 KB.');
      try {
        calibracion = JSON.parse((await archivoCalibracion.text()).replace(/^\uFEFF/, ''));
      } catch {
        throw new Error('No se pudo leer el JSON de calibración.');
      }
    }
    const datos = {
      ...estado.origen, modo: estado.tipoAnalisis,
      punto: estado.tipoAnalisis === 'todos' ? null : estado.punto,
      duracion: $('hasta-final').checked ? 0 : Number($('duracion').value),
      nombre: $('nombre-jugador').value,
      ocr: $('ocr').checked,
      osnet: $('osnet').checked,
      azul_blanco: $('azul-blanco').checked,
      camara_fija: individual && $('camara-fija').checked,
      depurar_reaparicion: individual && $('depurar-reaparicion').checked,
      calibracion,
    };
    const respuesta = await pedir('/api/analizar', {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(datos),
    });
    const { id } = await respuesta.json();
    let ultimo = -1;
    for (;;) {
      const trabajo = await (await pedir('/api/trabajo/' + id + '?desde=' + ultimo)).json();
      if (trabajo.previa) {
        mostrarPrevia(trabajo.previa);
        ultimo = trabajo.previa.frame;
      }
      $('avance').value = trabajo.progreso;
      aviso(trabajo.mensaje, trabajo.estado === 'error');
      if (trabajo.estado === 'error') break;
      if (trabajo.estado === 'listo') {
        await mostrarResultados(trabajo);
        break;
      }
      await new Promise((resolve) => setTimeout(resolve, 550));
    }
  } catch (error) {
    aviso(error.message, true);
  } finally {
    if (estado.modo === 'seguimiento') modo('cuadro');
    $('avance-imagen').removeAttribute('src');
    $('avance').hidden = true;
    bloquear(false);
  }
});

actualizarModoAnalisis();
iniciar();
