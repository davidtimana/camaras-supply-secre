"""Compara modelos de pose y de objetos sobre las imágenes de bench/imagenes/.

  uv run --group bench python bench/comparar.py            # todos
  uv run --group bench python bench/comparar.py rtmo-m     # solo los que contengan ese texto

Imágenes (locales, no se versionan: son de una casa real):
  piso_y_de_pie.jpg  cámara de casa (alta, gran angular): persona acostada con la cabeza hacia la cámara + persona de pie arriba a la izq.
  noche_vacio.jpg    misma cámara, de noche (IR), cuarto vacío: cualquier persona detectada es falso positivo.
  calle_de_pie.jpg   foto de calle con 4 personas de pie (bus.jpg de Ultralytics).
Salida: bench/salidas/<modelo>__<imagen>.jpg y bench/salidas/resultados.json
"""
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
from reglas import postura  # noqa: E402

IMAGENES = RAIZ / 'bench/imagenes'
SALIDAS = RAIZ / 'bench/salidas'
MODELOS = RAIZ / 'modelos'
ACOSTADA, DE_PIE_ARRIBA = (400, 260), (105, 60)  # puntos dentro de cada persona en piso_y_de_pie.jpg
OBJETOS = ['person', 'bottle', 'remote control', 'backpack', 'handbag', 'book', 'cell phone', 'money']
MP_A_COCO = [0, 2, 5, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]  # MediaPipe 33 -> COCO 17


def caja_de_kp(kp, umbral=0.3):
    pts = np.array([p[:2] for p in kp if p[2] >= umbral])
    if len(pts) == 0:
        return [0, 0, 0, 0]
    return [*pts.min(0).tolist(), *pts.max(0).tolist()]


def personas_kp(kps, scores):
    """(N,17,2) + (N,17) -> lista de detecciones con conf = media de los keypoints."""
    out = []
    for k, s in zip(kps, scores):
        kp = [[float(x), float(y), float(c)] for (x, y), c in zip(k, s)]
        out.append({'label': 'person', 'conf': float(np.mean(s)), 'box': caja_de_kp(kp), 'kp': kp})
    return out


# ---------- candidatos: cada uno devuelve una función img_bgr -> [ {label, conf, box, kp?} ] ----------

def yolo_pose(peso):
    from ultralytics import YOLO
    m = YOLO(peso)

    def run(img):
        r = m(img, conf=0.1, classes=[0], device='mps', verbose=False)[0]
        return [{'label': 'person', 'conf': c, 'box': b, 'kp': k} for c, b, k in
                zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist(), r.keypoints.data.tolist())]
    return run


def rtmlib_body(device='cpu', **kw):
    from rtmlib import Body
    m = Body(backend='onnxruntime', device=device, **kw)  # device='mps' = CoreML

    def run(img):
        kps, scores = m(img)
        return personas_kp(kps, scores)
    return run


def vitpose_hf(pose_id='usyd-community/vitpose-base-simple'):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, RTDetrForObjectDetection, VitPoseForPoseEstimation
    dev = 'mps'
    dp = AutoProcessor.from_pretrained('PekingU/rtdetr_r50vd_coco_o365')
    dm = RTDetrForObjectDetection.from_pretrained('PekingU/rtdetr_r50vd_coco_o365').to(dev)
    pp = AutoProcessor.from_pretrained(pose_id)
    pm = VitPoseForPoseEstimation.from_pretrained(pose_id).to(dev)

    def run(img):
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            out = dm(**dp(images=pil, return_tensors='pt').to(dev))
        det = dp.post_process_object_detection(out, target_sizes=torch.tensor([(pil.height, pil.width)]),
                                               threshold=0.1)[0]
        keep = det['labels'] == 0
        boxes, confs = det['boxes'][keep].cpu().numpy(), det['scores'][keep].cpu().tolist()
        if len(boxes) == 0:
            return []
        xywh = boxes.copy()
        xywh[:, 2:] -= xywh[:, :2]
        with torch.no_grad():
            pout = pm(**pp(pil, boxes=[xywh], return_tensors='pt').to(dev))
        res = pp.post_process_pose_estimation(pout, boxes=[xywh])[0]
        return [{'label': 'person', 'conf': c, 'box': b.tolist(),
                 'kp': [[float(x), float(y), float(s)] for (x, y), s in
                        zip(r['keypoints'].cpu().tolist(), r['scores'].cpu().tolist())]}
                for c, b, r in zip(confs, boxes, res)]
    return run


def mediapipe_pose():
    import urllib.request
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    tarea = MODELOS / 'pose_landmarker_heavy.task'
    if not tarea.exists():
        urllib.request.urlretrieve('https://storage.googleapis.com/mediapipe-models/pose_landmarker/'
                                   'pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task', tarea)
    det = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(tarea)), num_poses=5,
        min_pose_detection_confidence=0.1, running_mode=vision.RunningMode.IMAGE))

    def run(img):
        h, w = img.shape[:2]
        r = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        out = []
        for lm in r.pose_landmarks:
            kp = [[lm[i].x * w, lm[i].y * h, lm[i].visibility] for i in MP_A_COCO]
            out.append({'label': 'person', 'conf': float(np.mean([p[2] for p in kp])), 'box': caja_de_kp(kp), 'kp': kp})
        return out
    return run


def yolo_det(peso):
    from ultralytics import YOLO
    m = YOLO(peso)

    def run(img):
        r = m(img, conf=0.1, device='mps', verbose=False)[0]
        return [{'label': r.names[int(c)], 'conf': p, 'box': b} for c, p, b in
                zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
    return run


def yoloe(peso):
    from ultralytics import YOLOE
    m = YOLOE(peso)
    try:
        m.set_classes(OBJETOS)
    except TypeError:
        m.set_classes(OBJETOS, m.get_text_pe(OBJETOS))

    def run(img):
        r = m(img, conf=0.1, device='mps', verbose=False)[0]
        return [{'label': r.names[int(c)], 'conf': p, 'box': b} for c, p, b in
                zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
    return run


def rfdetr_det():
    from PIL import Image
    from rfdetr import RFDETRMedium
    m = RFDETRMedium()

    def run(img):
        d = m.predict(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), threshold=0.1)
        # class_id viene en ids COCO-91 (person=1); el nombre ya viene resuelto en d.data
        return [{'label': str(n), 'conf': float(p), 'box': b.tolist()}
                for n, p, b in zip(d.data['class_name'], d.confidence, d.xyxy)]
    return run


def grounding_dino():
    import torch
    from PIL import Image
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
    mid, dev = 'IDEA-Research/grounding-dino-tiny', 'mps'
    proc = AutoProcessor.from_pretrained(mid)
    m = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to(dev)
    texto = '. '.join(OBJETOS) + '.'

    def run(img):
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        inp = proc(images=pil, text=texto, return_tensors='pt').to(dev)
        with torch.no_grad():
            out = m(**inp)
        r = proc.post_process_grounded_object_detection(out, inp.input_ids, threshold=0.25, text_threshold=0.2,
                                                        target_sizes=[(pil.height, pil.width)])[0]
        labels = r.get('text_labels', r['labels'])
        return [{'label': l, 'conf': float(s), 'box': b.tolist()} for l, s, b in
                zip(labels, r['scores'].cpu(), r['boxes'].cpu())]
    return run


CANDIDATOS = [
    # nombre, tipo, licencia, fábrica
    ('yolo26n-pose', 'pose', 'AGPL-3.0', lambda: yolo_pose('yolo26n-pose.pt')),
    ('yolo26m-pose', 'pose', 'AGPL-3.0', lambda: yolo_pose('yolo26m-pose.pt')),
    ('yolo26x-pose', 'pose', 'AGPL-3.0', lambda: yolo_pose('yolo26x-pose.pt')),
    ('yolo11m-pose', 'pose', 'AGPL-3.0', lambda: yolo_pose('yolo11m-pose.pt')),
    ('rtmo-m', 'pose', 'Apache-2.0', lambda: rtmlib_body(pose='rtmo', mode='balanced')),
    ('rtmo-l', 'pose', 'Apache-2.0', lambda: rtmlib_body(pose='rtmo', mode='performance')),
    ('yolox-m+rtmpose-m', 'pose', 'Apache-2.0', lambda: rtmlib_body(mode='balanced')),
    ('yolox-x+rtmpose-x', 'pose', 'Apache-2.0', lambda: rtmlib_body(mode='performance')),
    ('rtmo-m-coreml', 'pose', 'Apache-2.0', lambda: rtmlib_body(pose='rtmo', mode='balanced', device='mps')),
    ('yolox-m+rtmpose-m-coreml', 'pose', 'Apache-2.0', lambda: rtmlib_body(mode='balanced', device='mps')),
    ('rtdetr+vitpose-b', 'pose', 'Apache-2.0', vitpose_hf),
    ('mediapipe-heavy', 'pose', 'Apache-2.0', mediapipe_pose),
    ('yolo26m', 'objetos', 'AGPL-3.0', lambda: yolo_det('yolo26m.pt')),
    ('rf-detr-m', 'objetos', 'Apache-2.0', rfdetr_det),
    ('yoloe-vocab-abierto', 'objetos', 'AGPL-3.0', lambda: yoloe('yoloe-26m-seg.pt')),
    ('grounding-dino-t', 'objetos', 'Apache-2.0', grounding_dino),
]


def contiene(box, pt):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


def dibujar(img, dets, umbral=0.3):
    img = img.copy()
    for d in dets:
        if d['conf'] < umbral:
            continue
        x1, y1, x2, y2 = map(int, d['box'])
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 120, 0), 2)
        cv2.putText(img, f"{d['label']} {d['conf']:.2f}", (x1, max(y1 - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.45, (255, 120, 0), 1)
        for x, y, c in d.get('kp') or []:
            if c >= 0.3:
                cv2.circle(img, (int(x), int(y)), 3, (0, 255, 0), -1)
    return img


def evaluar(nombre, tipo, run, imgs):
    fila = {}
    tiempos = []
    for nom_img, img in imgs.items():
        run(img)  # calentamiento
        for _ in range(5):
            t = time.perf_counter()
            dets = run(img)
            tiempos.append((time.perf_counter() - t) * 1000)
        cv2.imwrite(str(SALIDAS / f'{nombre}__{nom_img}.jpg'), dibujar(img, dets))
        personas = [d for d in dets if d['label'] == 'person']
        if nom_img == 'piso_y_de_pie':
            acostada = max((d for d in personas if contiene(d['box'], ACOSTADA)), key=lambda d: d['conf'], default=None)
            arriba = max((d for d in personas if contiene(d['box'], DE_PIE_ARRIBA)), key=lambda d: d['conf'],
                         default=None)
            fila['acostada_conf'] = round(acostada['conf'], 2) if acostada else None
            if acostada and acostada.get('kp'):
                fila['acostada_postura'] = postura(acostada['kp'], acostada['box'])
            fila['de_pie_arriba_conf'] = round(arriba['conf'], 2) if arriba else None
            if tipo == 'objetos':
                fila['objetos_piso'] = sorted({f"{d['label']}" for d in dets if d['conf'] >= 0.3})
        elif nom_img == 'noche_vacio':
            fila['falsos_noche'] = sum(d['conf'] >= 0.3 for d in personas)
        elif nom_img == 'calle_de_pie':
            fila['personas_calle'] = sum(d['conf'] >= 0.3 for d in personas)
            fila['de_pie_calle'] = sum(1 for d in personas if d['conf'] >= 0.3 and d.get('kp')
                                       and postura(d['kp'], d['box']) == 'de_pie')
    fila['ms'] = round(statistics.median(tiempos), 1)
    return fila


def main():
    SALIDAS.mkdir(parents=True, exist_ok=True)
    os.chdir(MODELOS)  # Ultralytics descarga los pesos al directorio actual
    imgs = {p.stem: cv2.imread(str(p)) for p in sorted(IMAGENES.glob('*.jpg'))}
    filtro = sys.argv[1] if len(sys.argv) > 1 else ''
    ruta = SALIDAS / 'resultados.json'
    resultados = json.loads(ruta.read_text()) if ruta.exists() else {}
    for nombre, tipo, licencia, fabrica in CANDIDATOS:
        if filtro not in nombre:
            continue
        print(f'== {nombre}', flush=True)
        try:
            t = time.perf_counter()
            run = fabrica()
            carga = round(time.perf_counter() - t, 1)
            fila = {'tipo': tipo, 'licencia': licencia, 'carga_s': carga, **evaluar(nombre, tipo, run, imgs)}
        except Exception as e:
            traceback.print_exc()
            fila = {'tipo': tipo, 'licencia': licencia, 'error': f'{type(e).__name__}: {e}'[:300]}
        resultados[nombre] = fila
        print(json.dumps(fila, ensure_ascii=False), flush=True)
        ruta.write_text(json.dumps(resultados, indent=1, ensure_ascii=False))


if __name__ == '__main__':
    main()
