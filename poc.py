"""POC: cámara WiFi (RTSP) -> YOLO26 pose + tracking -> alertas de caída (La Secre) o gesto sospechoso (Supply).

  uv run --env-file .env.sala poc.py --modo caida   # un .env.<camara> por cámara
  uv run --env-file .env.sala poc.py --modo robo
  uv run poc.py --modo caida --fuente video.mp4      # o --fuente 0 para la webcam del Mac

Cada alerta: línea JSON en stdout + foto en alertas/ + POST a ALERTA_WEBHOOK si está definida.
"""
import argparse
import json
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')  # TCP aguanta mejor el WiFi

import cv2
import torch
from ultralytics import YOLO

from reglas import ReglaCaida, Sostenido, gesto_ocultar, postura

ALERTAS = Path(__file__).parent / 'alertas'
ENFRIAMIENTO = 15.0  # s entre alertas del mismo tipo para la misma persona


def alertar(tipo, tid, frame, ultimo, camara):
    ahora = time.time()
    if ahora - ultimo.get((tipo, tid), 0) < ENFRIAMIENTO:
        return
    ultimo[(tipo, tid)] = ahora
    ALERTAS.mkdir(exist_ok=True)
    hora = time.strftime('%Y%m%d-%H%M%S')
    foto = ALERTAS / f"{hora}_{camara.replace(' ', '-')}_{tipo}_{tid}.jpg"
    cv2.imwrite(str(foto), frame)
    evento = {'camara': camara, 'tipo': tipo, 'persona': tid, 'hora': hora, 'foto': str(foto)}
    print(json.dumps(evento, ensure_ascii=False), flush=True)
    if url := os.environ.get('ALERTA_WEBHOOK'):
        req = urllib.request.Request(url, json.dumps(evento).encode(), {'Content-Type': 'application/json'})
        try:
            urllib.request.urlopen(req, timeout=5)
        except Exception as e:  # la alerta ya quedó en disco; no tumbar el monitoreo por el webhook
            print(f'webhook falló: {e}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modo', choices=['caida', 'robo'], required=True)
    ap.add_argument('--fuente', default=os.environ.get('CAMARA_URL', '0'))
    ap.add_argument('--nombre', default=os.environ.get('CAMARA_NOMBRE', 'camara'))
    ap.add_argument('--modelo', default=str(Path(__file__).parent / 'modelos/yolo26m-pose.pt'))
    ap.add_argument('--conf', type=float, default=0.25)  # gente acostada sale con confianza baja
    ap.add_argument('--sin-ventana', action='store_true')
    a = ap.parse_args()

    fuente = int(a.fuente) if a.fuente.isdigit() else a.fuente
    en_vivo = isinstance(fuente, int) or '://' in fuente
    device = 'mps' if torch.backends.mps.is_available() else None  # None: CUDA si hay, si no CPU
    modelo = YOLO(a.modelo)
    caida, gesto = ReglaCaida(), Sostenido(0.8)
    ultimo = {}
    cap = None

    try:
        while True:
            if cap is None:
                cap = cv2.VideoCapture(fuente)
            ok, img = cap.read()
            if not ok:
                if not en_vivo:
                    return
                print('stream caído; reconectando en 5 s', flush=True)
                cap.release()
                cap = None
                time.sleep(5)
                continue
            # ponytail: lectura e inferencia en el mismo hilo; si la inferencia va más lenta que la
            # cámara se acumula retraso -> pasar a un hilo lector que guarde solo el último frame
            t = time.monotonic() if en_vivo else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            r = modelo.track(img, persist=True, conf=a.conf, classes=[0], device=device, verbose=False)[0]
            frame = r.plot()
            if r.boxes.id is not None:
                for tid, box, kp in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(),
                                        r.keypoints.data.tolist()):
                    if a.modo == 'caida':
                        post = postura(kp, box)
                        etiqueta = post or '?'
                        for ev in caida(tid, t, post):
                            alertar(ev, tid, frame, ultimo, a.nombre)
                    else:
                        g = gesto_ocultar(kp)
                        etiqueta = 'mano-cintura' if g else ''
                        if gesto(tid, t, g):
                            alertar('gesto_sospechoso', tid, frame, ultimo, a.nombre)
                    cv2.putText(frame, f'#{tid} {etiqueta}', (int(box[0]), int(box[3]) + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            if not a.sin_ventana:
                cv2.imshow(f'{a.nombre} - {a.modo} (q para salir)', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    return
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()

if __name__ == '__main__':
    main()
