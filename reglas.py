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


def gesto_ocultar(kp):
    """Muñeca frente al torso, entre pecho y cadera (bolsillo, pretina, chaqueta, bolso).
    ponytail: heurística ingenua para filtrar candidatos, no detecta robo; el reemplazo es un
    clasificador de acciones entrenado con clips reales de la tienda."""
    h, c = punto_medio(kp, HOMBROS), punto_medio(kp, CADERAS)
    if not (h and c):
        return False
    torso = math.dist(h, c)
    if torso < 1:
        return False
    for i in MUNECAS:
        x, y, conf = kp[i]
        if conf < CONF_KP:
            continue
        frente_al_torso = abs(x - c[0]) < 0.25 * torso
        altura_cintura = h[1] + 0.5 * torso < y < c[1] + 0.25 * torso
        if frente_al_torso and altura_cintura:
            return True
    return False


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
    ponytail: una cama cuenta como suelo; para pacientes falta una zona 'cama' excluida."""

    def __init__(self, ventana=3.0, seg_suelo=2.0, seg_largo=60.0):
        self.ventana = ventana
        self.corta, self.larga = Sostenido(seg_suelo), Sostenido(seg_largo)
        self.en_suelo, self.ultimo_de_pie = {}, {}

    def __call__(self, tid, t, post):
        if post == 'de_pie':
            self.ultimo_de_pie[tid] = t
            self.en_suelo[tid] = False
        elif post == 'suelo':
            self.en_suelo[tid] = True
        # post None (ambigua) no cambia el estado: no rompe la cuenta por un frame malo
        abajo = self.en_suelo.get(tid, False)
        eventos = []
        if self.corta(tid, t, abajo):
            inicio = self.corta.desde[tid]
            if inicio - self.ultimo_de_pie.get(tid, -1e9) <= self.ventana:
                eventos.append('caida')
        if self.larga(tid, t, abajo):
            eventos.append('en_suelo')
        return eventos
