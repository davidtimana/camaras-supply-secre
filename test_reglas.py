"""uv run python test_reglas.py"""
from reglas import ReglaCaida, postura


def persona(hombro, cadera, muneca=None):
    kp = [(0, 0, 0.0)] * 17
    kp[5] = kp[6] = (*hombro, 0.9)
    kp[11] = kp[12] = (*cadera, 0.9)
    if muneca:
        kp[9] = (*muneca, 0.9)
    return kp


DE_PIE = persona((100, 100), (100, 200))
ACOSTADO = persona((100, 300), (200, 310))
CAJA_DE_PIE, CAJA_ACOSTADO = (60, 50, 140, 400), (40, 270, 300, 340)

assert postura(DE_PIE, CAJA_DE_PIE) == 'de_pie'
assert postura(ACOSTADO, CAJA_ACOSTADO) == 'suelo'
# Caso real (cámara de prueba en casa): acostada con la cabeza hacia la cámara (torso de 14 px en caja de 185 px)
assert postura(persona((406, 232), (419, 228)), (280, 170, 472, 355)) == 'suelo'
assert postura([(0, 0, 0.0)] * 17, CAJA_ACOSTADO) == 'suelo'      # sin keypoints: por forma
assert postura([(0, 0, 0.0)] * 17, (0, 0, 100, 100)) is None

# Caída: de pie, cae, 2 s en el suelo -> una sola alerta 'caida'
r = ReglaCaida(ventana=3, seg_suelo=2, seg_largo=60)
assert r(1, 0.0, 'de_pie') == []
assert r(1, 0.5, 'suelo') == []
assert r(1, 1.5, None) == []                 # frame ambiguo no corta la cuenta
assert r(1, 2.6, 'suelo') == ['caida']
assert r(1, 3.0, 'suelo') == []              # no repite
assert r(1, 61.0, 'suelo') == ['en_suelo']   # mucho tiempo abajo
assert r(1, 62.0, 'de_pie') == []            # se levanta: se rearma

# Ya acostado desde el inicio (cama): no es caída, solo 'en_suelo' tras seg_largo
r = ReglaCaida(seg_suelo=2, seg_largo=10)
assert r(2, 0.0, 'suelo') == [] and r(2, 3.0, 'suelo') == [] and r(2, 10.0, 'suelo') == ['en_suelo']

# El tracker pierde a la persona al caer y le da otro número: el id nuevo hereda el 'de pie'
r = ReglaCaida(ventana=3, seg_suelo=2, seg_largo=60)
assert r(1, 0.0, 'de_pie', (100, 50, 160, 250)) == []
assert r(5, 0.6, 'suelo', (60, 200, 260, 260)) == []     # id 1 ya no aparece
assert r(5, 2.7, 'suelo', (60, 200, 260, 260)) == ['caida']
# ...pero no si el que estaba de pie sigue a la vista (cuidador junto a alguien acostado)
r = ReglaCaida(ventana=3, seg_suelo=2, seg_largo=60)
for tt in (0.0, 0.5, 1.0, 2.0, 2.7):
    assert r(1, tt, 'de_pie', (100, 50, 160, 250)) == []
    assert r(5, tt + 0.6, 'suelo', (60, 200, 260, 260)) == []
# ...ni si el id perdido estaba lejos
r = ReglaCaida(ventana=3, seg_suelo=2, seg_largo=60)
assert r(1, 0.0, 'de_pie', (500, 50, 560, 250)) == []
assert r(5, 0.6, 'suelo', (60, 200, 260, 260)) == [] and r(5, 2.7, 'suelo', (60, 200, 260, 260)) == []

print('ok')

# ---------------------------------------------------------------- robos
import math  # noqa: E402

from reglas import ReglaCaja, ReglaOcultamiento, ZonaObjetos, normalizar  # noqa: E402


def cuerpo(muneca_der, codo_der=None, giro=0.0):
    """Persona de pie: cadera (100,200), hombros (100,100), torso 100 px. giro rota todo (radianes)."""
    pts = {0: (100, 70), 5: (85, 100), 6: (115, 100), 7: (80, 150), 8: codo_der or (120, 150),
           9: (80, 195), 10: muneca_der, 11: (90, 200), 12: (110, 200), 15: (90, 380), 16: (110, 380)}
    kp = [(0, 0, 0.0)] * 17
    for i, (x, y) in pts.items():
        dx, dy = x - 100, y - 200
        kp[i] = (100 + dx * math.cos(giro) - dy * math.sin(giro), 200 + dx * math.sin(giro) + dy * math.cos(giro), 0.9)
    return kp


# normalizar: la cadera queda en (0,0) y los hombros en (0,-1) aunque el cuerpo esté inclinado
for giro in (0.0, 0.6, -1.2):
    kn = normalizar(cuerpo((140, 230), giro=giro))
    hx, hy = (kn[5][0] + kn[6][0]) / 2, (kn[5][1] + kn[6][1]) / 2
    cx, cy = (kn[11][0] + kn[12][0]) / 2, (kn[11][1] + kn[12][1]) / 2
    assert abs(cx) < 1e-6 and abs(cy) < 1e-6 and abs(hx) < 1e-6 and abs(hy + 1) < 1e-6, (giro, hx, hy)

ESTIRADA = dict(muneca_der=(200, 100), codo_der=(150, 100))   # brazo horizontal: agarra algo del estante
BOLSILLO = dict(muneca_der=(118, 214), codo_der=(130, 160))   # mano en el bolsillo derecho
COLGANDO = dict(muneca_der=(150, 260), codo_der=(130, 160))   # brazo suelto al costado, lejos del cuerpo

# Alcanzar y luego esconder -> alerta tras 0.5 s; esconder sin alcanzar antes -> nada
r = ReglaOcultamiento()
assert not r(1, 0.0, cuerpo(**ESTIRADA))
assert not r(1, 1.0, cuerpo(**BOLSILLO))
assert r(1, 1.6, cuerpo(**BOLSILLO))
r = ReglaOcultamiento()
assert not any(r(2, t, cuerpo(**BOLSILLO)) for t in (0.0, 1.0, 2.0))      # mano al bolsillo sin agarrar nada
assert not any(r(3, t, cuerpo(**COLGANDO)) for t in (0.0, 1.0, 2.0))
r = ReglaOcultamiento()
assert not r(4, 0.0, cuerpo(**ESTIRADA)) and not r(4, 4.0, cuerpo(**BOLSILLO)) and not r(4, 5.0, cuerpo(**BOLSILLO))  # >3 s

# Caja: mano en el cajón sin venta -> alerta; con venta en los últimos 30 s -> nada
CAJON = (0, 0, 300, 300)
mano_en_cajon = cuerpo((118, 214))
c = ReglaCaja(ventana=30, seg=0.3)
assert not c(1, 0.0, mano_en_cajon, CAJON) and c(1, 0.4, mano_en_cajon, CAJON)
c = ReglaCaja(ventana=30, seg=0.3)
c.venta(0.0)
assert not c(1, 10.0, mano_en_cajon, CAJON) and not c(1, 10.4, mano_en_cajon, CAJON)
assert not c(1, 11.0, cuerpo((118, 214)), (500, 500, 600, 600))           # sale de la zona: se rearma
assert c(1, 50.0, mano_en_cajon, CAJON) is False and c(1, 50.4, mano_en_cajon, CAJON)  # venta ya vencida

# Zona: control remoto en la mesa, alguien mete la mano, zona libre y ya no está -> alerta
z = ZonaObjetos(seg_libre=1.0, muestras=3)
t = 0.0
for _ in range(3):
    assert z(t, {'remote control': 1, 'bottle': 1}, []) is None; t += 0.2
assert z(t, None, [7]) is None; t += 0.2                                  # persona tapa la zona
assert z(t, {}, [7]) is None; t += 0.2                                    # tapado: no cuenta como faltante
for _ in range(8):
    res = z(t, {'bottle': 1}, []); t += 0.2
    if res:
        break
assert res == (['remote control'], [7]), res
# Visita sin llevarse nada -> sin alerta
z = ZonaObjetos(seg_libre=1.0, muestras=3)
for i in range(3):
    z(i * 0.2, {'bottle': 1}, [])
z(1.0, None, [3])
assert all(z(1.2 + i * 0.2, {'bottle': 1}, []) is None for i in range(10))

print('ok robos')
