"""uv run python test_reglas.py"""
from reglas import ReglaCaida, gesto_ocultar, postura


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

# Gesto: mano frente a la cintura sí; mano colgando al costado no
assert gesto_ocultar(persona((100, 100), (100, 200), muneca=(105, 190)))
assert not gesto_ocultar(persona((100, 100), (100, 200), muneca=(160, 210)))
assert not gesto_ocultar(persona((100, 100), (100, 200), muneca=(100, 110)))  # mano en el pecho alto

print('ok')
