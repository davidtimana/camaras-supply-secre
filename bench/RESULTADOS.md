# Comparativa de modelos (2026-12-03)

`uv run --group bench python bench/comparar.py` · Mac Apple Silicon (MPS) · 3 imágenes: es **indicativo, no estadístico**.

Imágenes: cámara de casa V380 640×368, alta y gran angular, con una persona acostada con la cabeza hacia la cámara y otra de pie cortada arriba; la misma cámara de noche (IR) con el cuarto vacío; y una foto de calle con 4 personas de pie.

## Pose (caídas)

| Modelo | Licencia | ms/frame | Acostada (conf) | Regla → `suelo` | De pie cortada | Calle 4/4 | Falsos noche |
|---|---|---|---|---|---|---|---|
| yolo26n-pose | AGPL | 19–24 | 0.40 | no | 0.79 | 4 | 0 |
| **yolo26m-pose** (actual) | AGPL | 43 | 0.61 | **sí** | 0.81 | 4 | 0 |
| **yolo11m-pose** | AGPL | 42 | **0.89** | **sí** | 0.89 | 4 | 0 |
| yolo26x-pose | AGPL | 85 | 0.78 | sí | 0.86 | 4 | 0 |
| **RT-DETR + ViTPose-b** | Apache-2.0 | 298 | **0.87** | no (*) | 0.84 | 4 | 0 |
| YOLOX-m + RTMPose-m | Apache-2.0 | 287 (CPU) | 0.44 | no | 0.38 | 4 | 0 |
| YOLOX-x + RTMPose-x | Apache-2.0 | 1205 (CPU) | 0.55 | no | 0.41 | 4 | 0 |
| RTMO-m | Apache-2.0 | 210 CPU / 107 CoreML | — | — | 0.26 | 3 | 0 |
| RTMO-l | Apache-2.0 | 412 (CPU) | 0.74 | no | — | 3 | 0 |
| MediaPipe heavy | Apache-2.0 | 333 | 0.98 | no | — | **1** | 0 |

(*) ViTPose ubica bien el cuerpo, pero en ese frame la persona está casi en cuatro patas y la regla la deja como ambigua. La regla de `reglas.py` quedó calibrada con los keypoints de YOLO.

## Objetos (base del modo "producto que desaparece")

| Modelo | Licencia | ms/frame | Objetos encontrados en el cuarto (conf ≥ 0.3) |
|---|---|---|---|
| yolo26m | AGPL | 42 | book, person, remote, refrigerator ✗ |
| RF-DETR-M | Apache-2.0 | 64 | backpack, book, person, remote, bench ✗, suitcase ✗ |
| **YOLOE-26m (vocabulario abierto)** | AGPL | 56 | book, **bottle**, person, remote control |
| Grounding DINO tiny (vocabulario abierto) | Apache-2.0 | 744 | backpack, book, **bottle**, cell phone (?), handbag, person, remote control |

Ningún detector COCO (yolo26m, RF-DETR) encontró la botella aplastada del piso; los de vocabulario abierto sí, y además aceptan clases que COCO no tiene ("billete", "cajón de dinero", "producto en estante").

## Opciones para mañana

1. **Seguir con YOLO, cambiando a `yolo11m-pose`**: misma velocidad que yolo26m y más confianza en la persona acostada (0.89 contra 0.61). Es el cambio más barato. La licencia es AGPL, así que para venderlo habría que pagar la licencia Enterprise de Ultralytics o publicar el código.
2. **Ruta sin AGPL para producto**: RT-DETR + ViTPose-b (Apache). Es el más preciso de los Apache y nunca dio falsos positivos de noche. Corre a unos 3 fps en el Mac, suficiente para caídas (una caída dura alrededor de 1 s y la regla pide 2 s en el suelo); en una GPU NVIDIA va mucho más rápido. Hay que recalibrar `reglas.py` con sus keypoints.
3. **Robo de productos**: YOLOE para el POC (rápido) o Grounding DINO en la ruta Apache, con la regla "el objeto estaba en la zona y ya no está, y había una persona cerca".

Descartados: MediaPipe (en la calle solo detectó 1 de 4 personas, así que no sirve para supermercado), RTMO (débil con esta cámara alta) y YOLOX+RTMPose (lento y con poca confianza). YOLOX+RTMPose sobre CoreML falla en onnxruntime.

## Qué falta para decidir en serio
- Un set de 20–30 clips cortos actuados (caídas, sentarse, agacharse, acostarse en la cama) para medir aciertos y falsas alarmas, y no solo 3 fotos.
- Que la decisión "¿está en el suelo?" deje de ser una regla a mano. Opciones: un clasificador pequeño sobre secuencias de keypoints, o confirmar cada alerta con un modelo de visión y lenguaje mirando la foto.

# Robos: qué hay gratis (búsqueda 2026-12-04)

- **[vigie](https://github.com/Polluxgnr/vigie)** (AGPL): el más serio, solo con esqueletos (no guarda imágenes). Fue evaluado con robos reales del dataset PoseLift. Con 0.6 falsas alarmas por hora atrapa el **2%** de los robos; en "modo revisión" (16 falsas/hora) atrapa el 35%. No publica modelos entrenados: hay que entrenarlo (unas 3 h en CPU con RetailS). Conclusión del propio autor: sirve para "marcar este clip para revisar", no como alarma autónoma. De ahí tomamos la idea de medir en unidades de torso y la señal "alcanzar y luego esconder".
- **[RetailS / PoseLift](https://github.com/TeCSAR-UNCC/RetailS)** (UNC Charlotte): dataset de poses de una tienda real con 20M de frames normales y cientos de robos actuados y reales. Es la base para entrenar un clasificador propio.
- **Modelos "shoplifting" de Roboflow Universe** (p. ej. [Stevens](https://universe.roboflow.com/stevens-institute-of-technology-xjltl/shoplifting-detection-oxvwp)): clasifican frames sueltos y reportan mAP 99%, lo que suele indicar frames del mismo video en entrenamiento y prueba. No los tomaría en serio sin probarlos con video propio.
- **Cajeros**: [sweethearting-detection](https://github.com/MuhamedEminKrd/sweethearting-detection) (escaneo falso), [Naol-Monitoring](https://github.com/nawacod/Naol-Monitoring) (dinero al bolsillo en el POS, depende de Google Vertex AI) y un [dataset de 259 imágenes](https://universe.roboflow.com/ayaan-falfl/cash-counter-theft). No encontré nada abierto que cruce el cajón con las ventas del POS, que es justo lo que Supply puede hacer.

Lo que implementa `poc.py` con esto:

| Modo / alerta | Cómo decide | Por qué así |
|---|---|---|
| `caja` → `caja_sin_venta` | Mano en la zona del cajón ≥ 0.3 s sin venta en los últimos 30 s (`POST /venta` o tecla `v`) | Cruza la cámara con el POS: casi sin falsas alarmas y muy difícil de imitar sin los datos de ventas |
| `robo` + `--zona` → `producto_retirado` | YOLOE cuenta los objetos de la zona con la zona libre, antes y después de que alguien meta la mano | Robusto a que la persona tape el estante; la foto muestra a quien metió la mano |
| `robo` → `ocultamiento` | La mano se estiró (agarró algo) y en ≤ 3 s quedó en el bolsillo, la pretina o pegada al torso ≥ 0.5 s, en unidades de torso | Reemplaza la regla "mano en la cintura", que marcaba a cualquiera con los brazos cruzados. Como dice vigie: es para revisar, no para acusar |
