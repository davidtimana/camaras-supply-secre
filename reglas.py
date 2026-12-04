"""Reglas sobre keypoints COCO (17 puntos, cada uno (x, y, conf)). Sin dependencias: se prueban solas."""
import math

HOMBROS, CADERAS, MUNECAS = (5, 6), (11, 12), (9, 10)

# Perillas de calibración: dependen del ángulo/altura de cada cámara. Ajustar mirando la ventana.
CONF_KP = 0.3          # confianza mínima de un keypoint para usarlo
ANG_SUELO = 60         # grados del torso respecto a la vertical para considerar "acostado"
ANG_DE_PIE = 30
ASPECTO_SUELO = 1.3    # ancho/alto de la caja: persona acostada es más ancha que alta
ASPECTO_DE_PIE = 0.8
TORSO_CORTO = 0.15     # torso visible / alto de caja: acostado con cabeza o pies hacia la cámara


def punto_medio(kp, idx):
    pts = [kp[i][:2] for i in idx if kp[i][2] >= CONF_KP]
    if not pts:
        return None
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def postura(kp, box):
    """'suelo' | 'de_pie' | None (ambigua: sentado, agachado, puntos poco visibles)."""
    x1, y1, x2, y2 = box
    aspecto = (x2 - x1) / max(y2 - y1, 1)
    h, c = punto_medio(kp, HOMBROS), punto_medio(kp, CADERAS)
    if h and c:
        if math.dist(h, c) < TORSO_CORTO * (y2 - y1):
            return 'suelo'  # ponytail: agacharse de frente a la cámara también lo cumple; lo frena exigir 2 s
        ang = math.degrees(math.atan2(abs(c[0] - h[0]), abs(c[1] - h[1]) + 1e-6))  # 0 = vertical
        if ang > ANG_SUELO and aspecto > 0.9:
            return 'suelo'
        if ang < ANG_DE_PIE and aspecto < ASPECTO_DE_PIE:
            return 'de_pie'
    # ponytail: sin hombros/caderas solo queda la forma de la caja; falla con cámaras cenitales
    if aspecto > ASPECTO_SUELO:
        return 'suelo'
    return None


class Sostenido:
    """Devuelve True una sola vez cuando cond lleva >= seg segundos seguidos para ese id.
    Se rearma cuando cond vuelve a False."""

    def __init__(self, seg):
        self.seg, self.desde, self.disparado = seg, {}, set()

    def __call__(self, tid, t, cond):
        if not cond:
            self.desde.pop(tid, None)
            self.disparado.discard(tid)
            return False
        inicio = self.desde.setdefault(tid, t)
        if t - inicio >= self.seg and tid not in self.disparado:
            self.disparado.add(tid)
            return True
        return False


class ReglaCaida:
    """'caida': pasó de pie -> suelo en <= ventana s y sigue en el suelo seg_suelo s.
    'en_suelo': lleva seg_largo s acostado (también avisa si ya estaba acostado al arrancar).
    Con box: si el tracker cambia el número durante la caída, el id nuevo hereda el 'de pie' de un id
    que dejó de verse cerca (a menos de un alto de cuerpo) en la ventana.
    ponytail: una cama cuenta como suelo; para pacientes falta una zona 'cama' excluida."""

    def __init__(self, ventana=3.0, seg_suelo=2.0, seg_largo=60.0):
        self.ventana = ventana
        self.corta, self.larga = Sostenido(seg_suelo), Sostenido(seg_largo)
        self.en_suelo, self.ultimo_de_pie, self.visto, self.caja_de_pie = {}, {}, {}, {}

    def _de_pie_perdido_cerca(self, tid, inicio, box):
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for otro, (bx1, by1, bx2, by2) in self.caja_de_pie.items():
            if (otro != tid and self.visto[otro] < inicio  # el otro desapareció antes de que este cayera
                    and inicio - self.ultimo_de_pie[otro] <= self.ventana
                    and math.dist((cx, cy), ((bx1 + bx2) / 2, (by1 + by2) / 2)) <= by2 - by1):
                return True
        return False

    def __call__(self, tid, t, post, box=None):
        self.visto[tid] = t
        if post == 'de_pie':
            self.ultimo_de_pie[tid] = t
            self.en_suelo[tid] = False
            if box:
                self.caja_de_pie[tid] = box
        elif post == 'suelo':
            self.en_suelo[tid] = True
        # post None (ambigua) no cambia el estado: no rompe la cuenta por un frame malo
        abajo = self.en_suelo.get(tid, False)
        eventos = []
        if self.corta(tid, t, abajo):
            inicio = self.corta.desde[tid]
            if (inicio - self.ultimo_de_pie.get(tid, -1e9) <= self.ventana
                    or (box and self._de_pie_perdido_cerca(tid, inicio, box))):
                eventos.append('caida')
        if self.larga(tid, t, abajo):
            eventos.append('en_suelo')
        return eventos


# ---------------------------------------------------------------- robos
# Idea tomada de vigie (github.com/Polluxgnr/vigie, AGPL): medir la mano en "unidades de torso" con el
# cuerpo rotado a vertical, así la regla no depende de la altura ni del ángulo de la cámara.
# Los hallazgos de vigie con robos reales: una regla de gestos sola atrapa poco sin llenar de falsas
# alarmas; sirve para marcar clips a revisar, no como alarma autónoma.

CODOS = (7, 8)
BOLSILLOS = ((-0.25, 0.15), (0.25, 0.15))  # bajo la cadera, a cada lado (unidades de torso)
ALCANCE = 0.8          # brazo estirado: muñeca-hombro / largo del brazo
CERCA_CUERPO = 0.35    # muñeca a bolsillo o línea del torso (unidades de torso)
VENTANA_ALCANCE = 3.0  # s: "alcanzó algo" cuenta si pasó en los últimos 3 s


def normalizar(kp):
    """Keypoints a ejes del cuerpo: cadera en (0,0), hombros en (0,-1), y hacia abajo.
    None si el torso no se ve o se ve demasiado corto (escorzo: no se puede medir)."""
    h, c = punto_medio(kp, HOMBROS), punto_medio(kp, CADERAS)
    if not (h and c):
        return None
    vx, vy = h[0] - c[0], h[1] - c[1]
    largo = math.hypot(vx, vy)
    ys = [p[1] for p in kp if p[2] >= CONF_KP]
    if largo < 1 or largo < TORSO_CORTO * (max(ys) - min(ys) + 1):
        return None
    cos, sin = -vy / largo, -vx / largo  # rotación que lleva el torso a (0,-1)
    out = []
    for x, y, conf in kp:
        dx, dy = (x - c[0]) / largo, (y - c[1]) / largo
        out.append((dx * cos - dy * sin, dx * sin + dy * cos, conf))
    return out


def _dist_segmento(p, a, b):
    ax, ay = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * ax + (p[1] - a[1]) * ay) / (ax * ax + ay * ay or 1e-9)))
    return math.dist(p, (a[0] + t * ax, a[1] + t * ay))


def manos(kp_norm):
    """Por cada mano visible: (indice_muneca, alcance 0-1+, distancia al escondite más cercano)."""
    out = []
    for hombro, codo, mun in ((5, 7, 9), (6, 8, 10)):
        s, e, w = kp_norm[hombro], kp_norm[codo], kp_norm[mun]
        if min(s[2], e[2], w[2]) < CONF_KP:
            continue
        brazo = math.dist(s[:2], e[:2]) + math.dist(e[:2], w[:2])
        alcance = math.dist(s[:2], w[:2]) / max(brazo, 1e-6)
        escondite = min(min(math.dist(w[:2], b) for b in BOLSILLOS),
                        _dist_segmento(w[:2], (0, 0.2), (0, -0.9)))  # bolsillos o pegado al torso
        out.append((mun, alcance, escondite))
    return out


class ReglaOcultamiento:
    """'ocultamiento': una mano se estiró (agarró algo) y en <= 3 s quedó pegada al cuerpo
    (bolsillo, pretina, bajo la camisa) al menos 0.5 s. Cruzar los brazos sin estirarlos antes no cuenta."""

    def __init__(self, seg=0.5):
        self.ultimo_alcance = {}  # (tid, mano) -> t
        self.sostenido = Sostenido(seg)

    def __call__(self, tid, t, kp):
        kn = normalizar(kp)
        if kn is None:
            return False
        oculta = False
        for mano, alcance, escondite in manos(kn):
            if alcance >= ALCANCE and escondite > CERCA_CUERPO:
                self.ultimo_alcance[(tid, mano)] = t
            elif escondite <= CERCA_CUERPO and t - self.ultimo_alcance.get((tid, mano), -1e9) <= VENTANA_ALCANCE:
                oculta = True
        return self.sostenido(tid, t, oculta)


def en_zona(p, zona):
    """zona = (x1, y1, x2, y2) en píxeles."""
    return zona[0] <= p[0] <= zona[2] and zona[1] <= p[1] <= zona[3]


def munecas_en_zona(kp, zona):
    return any(kp[i][2] >= CONF_KP and en_zona(kp[i][:2], zona) for i in MUNECAS)


class ReglaCaja:
    """'caja_sin_venta': una mano entra a la zona de la caja (cajón del dinero) >= seg s y no hubo
    venta registrada en el POS en los últimos `ventana` s. Las ventas llegan con venta(t)."""

    def __init__(self, ventana=30.0, seg=0.3):
        self.ventana, self.ventas = ventana, []
        self.sostenido = Sostenido(seg)

    def venta(self, t):
        self.ventas.append(t)
        self.ventas = self.ventas[-50:]

    def __call__(self, tid, t, kp, zona):
        if not self.sostenido(tid, t, munecas_en_zona(kp, zona)):
            return False
        return not any(0 <= t - v <= self.ventana for v in self.ventas)


class ZonaObjetos:
    """'producto_retirado': compara los objetos de la zona (estante, mesa, bodega) antes de que
    alguien meta la mano y después de que la zona quede libre. Comparar solo con la zona libre evita
    que una persona parada al frente "desaparezca" los productos que tapa.
    Devuelve (etiquetas_que_faltan, ids_que_estuvieron) una vez, o None."""

    def __init__(self, seg_libre=1.5, muestras=5):
        self.seg_libre, self.muestras = seg_libre, muestras
        self.antes = None          # conteo por etiqueta con la zona libre, antes de la visita
        self.recientes = []        # últimos conteos con la zona libre
        self.visitantes = set()
        self.libre_desde = None

    @staticmethod
    def _estable(conteos):
        etiquetas = {e for c in conteos for e in c}
        return {e: sorted(c.get(e, 0) for c in conteos)[len(conteos) // 2] for e in etiquetas}  # mediana

    def __call__(self, t, conteo, ids_en_zona):
        """conteo: {etiqueta: n} de objetos dentro de la zona en este frame (None si no se midió)."""
        if ids_en_zona:
            if self.antes is None and self.recientes:
                self.antes = self._estable(self.recientes)
            self.visitantes |= set(ids_en_zona)
            self.libre_desde, self.recientes = None, []
            return None
        if self.libre_desde is None:
            self.libre_desde = t
        if conteo is not None:
            self.recientes = (self.recientes + [conteo])[-self.muestras:]
        if self.antes is None or t - self.libre_desde < self.seg_libre or len(self.recientes) < self.muestras:
            return None
        despues = self._estable(self.recientes)
        faltan = sorted(e for e, n in self.antes.items() if despues.get(e, 0) < n)
        visitantes = sorted(self.visitantes)
        self.antes, self.visitantes = None, set()
        return (faltan, visitantes) if faltan else None
