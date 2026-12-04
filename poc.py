"""POC: cámara WiFi (RTSP) -> YOLO pose + tracking -> alertas.

Modos:
  caida  La Secre: persona que pasa de pie a suelo y se queda ahí.
  robo   Supply, clientes: 'ocultamiento' (alcanza algo y lo lleva al bolsillo/pretina) y, si hay --zona,
         'producto_retirado' (un objeto de la zona ya no está cuando la zona queda libre; YOLOE).
  caja   Supply, cajero: 'caja_sin_venta' (mano en el cajón del dinero sin venta registrada en 30 s).
         Las ventas llegan por POST http://127.0.0.1:8765/venta (lo llamaría el POS) o tecla 'v' en la ventana.

  uv run --env-file .env.sala poc.py --marcar-zona            # dibuja la zona y copia la línea ZONA=... al .env
  uv run --env-file .env.sala poc.py --modo caida             # un .env.<camara> por cámara
  uv run --env-file .env.sala poc.py --modo robo
  uv run --env-file .env.sala poc.py --modo caja
  uv run poc.py --modo caida --fuente video.mp4               # o --fuente 0 para la webcam del Mac

Cada alerta: línea JSON en stdout + foto en alertas/ + POST a ALERTA_WEBHOOK si está definida.
"""
import argparse
import json
import os
import threading
import time
import urllib.request
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp')  # TCP aguanta mejor el WiFi

import cv2
import torch
from ultralytics import YOLO

from reglas import (ReglaCaida, ReglaCaja, ReglaOcultamiento, ZonaObjetos, en_zona, munecas_en_zona,
                    postura)

RAIZ = Path(__file__).resolve().parent  # absoluta: YOLOE cambia el directorio actual
ALERTAS = RAIZ / 'alertas'
ENFRIAMIENTO = 15.0   # s entre alertas del mismo tipo para la misma persona
CADA_N_OBJETOS = 5    # ponytail: YOLOE cada 5 frames (los productos no se mueven rápido); bajar si se escapan
OBJETOS = 'bottle,cell phone,remote control,book,cup,box,wallet,banknote,bag'
AMARILLO, ROJO, VERDE = (0, 255, 255), (0, 0, 255), (0, 200, 0)


def alertar(tipo, quien, frame, ultimo, camara, **extra):
    ahora = time.time()
    if ahora - ultimo.get((tipo, str(quien)), 0) < ENFRIAMIENTO:
        return
    ultimo[(tipo, str(quien))] = ahora
    ALERTAS.mkdir(exist_ok=True)
    hora = time.strftime('%Y%m%d-%H%M%S')
    foto = ALERTAS / f"{hora}_{camara.replace(' ', '-')}_{tipo}.jpg"
    cv2.imwrite(str(foto), frame)
    evento = {'camara': camara, 'tipo': tipo, 'persona': quien, 'hora': hora, 'foto': str(foto), **extra}
    print(json.dumps(evento, ensure_ascii=False), flush=True)
    if url := os.environ.get('ALERTA_WEBHOOK'):
        req = urllib.request.Request(url, json.dumps(evento).encode(), {'Content-Type': 'application/json'})
        try:
            urllib.request.urlopen(req, timeout=5)
        except Exception as e:  # la alerta ya quedó en disco; no tumbar el monitoreo por el webhook
            print(f'webhook falló: {e}', flush=True)


def escuchar_ventas(caja, puerto):
    """POST /venta -> registra una venta ahora. Solo escucha en 127.0.0.1."""
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            ok = self.path.rstrip('/') == '/venta'
            if ok:
                caja.venta(time.monotonic())
                print(json.dumps({'venta_registrada': time.strftime('%H:%M:%S')}), flush=True)
            self.send_response(200 if ok else 404)
            self.end_headers()

        def log_message(self, *args):
            pass
    srv = ThreadingHTTPServer(('127.0.0.1', puerto), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()


def zona_px(zona_norm, img):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = zona_norm
    return (x1 * w, y1 * h, x2 * w, y2 * h)


def marcar_zona(fuente):
    cap = cv2.VideoCapture(fuente)
    for _ in range(5):
        ok, img = cap.read()
    cap.release()
    if not ok:
        raise SystemExit('no pude leer la cámara')
    x, y, w, h = cv2.selectROI('Arrastra la zona y presiona ENTER', img, showCrosshair=False)
    cv2.destroyAllWindows()
    if not w or not h:
        raise SystemExit('zona vacía')
    H, W = img.shape[:2]
    print(f'Agrega esta línea a tu .env de la cámara:\nZONA={x / W:.3f},{y / H:.3f},{(x + w) / W:.3f},{(y + h) / H:.3f}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--modo', choices=['caida', 'robo', 'caja'])
    ap.add_argument('--fuente', default=os.environ.get('CAMARA_URL', '0'))
    ap.add_argument('--nombre', default=os.environ.get('CAMARA_NOMBRE', 'camara'))
    ap.add_argument('--zona', default=os.environ.get('ZONA'), help='x1,y1,x2,y2 en fracción del cuadro (0-1)')
    ap.add_argument('--objetos', default=os.environ.get('OBJETOS', OBJETOS), help='qué vigilar en la zona (inglés)')
    ap.add_argument('--puerto-pos', type=int, default=int(os.environ.get('POS_PUERTO', 8765)))
    ap.add_argument('--modelo', default=str(RAIZ / 'modelos/yolo26m-pose.pt'))
    ap.add_argument('--modelo-objetos', default=str(RAIZ / 'modelos/yoloe-26m-seg.pt'))
    ap.add_argument('--conf', type=float, default=0.25)  # gente acostada sale con confianza baja
    ap.add_argument('--sin-ventana', action='store_true')
    ap.add_argument('--marcar-zona', action='store_true')
    a = ap.parse_args()

    fuente = int(a.fuente) if a.fuente.isdigit() else a.fuente
    if a.marcar_zona:
        return marcar_zona(fuente)
    if not a.modo:
        ap.error('falta --modo (o --marcar-zona)')
    zona_norm = tuple(float(v) for v in a.zona.split(',')) if a.zona else None
    if a.modo == 'caja' and not zona_norm:
        ap.error('el modo caja necesita la zona del cajón: corre primero --marcar-zona')

    en_vivo = isinstance(fuente, int) or '://' in fuente
    device = 'mps' if torch.backends.mps.is_available() else None  # None: CUDA si hay, si no CPU
    modelo = YOLO(a.modelo)
    caida, ocultamiento, caja, zona_obj = ReglaCaida(), ReglaOcultamiento(), ReglaCaja(), ZonaObjetos()
    detector = None
    if a.modo == 'robo' and zona_norm:
        from ultralytics import YOLOE
        os.chdir(RAIZ / 'modelos')  # YOLOE descarga su modelo de texto al directorio actual
        detector = YOLOE(a.modelo_objetos)
        clases = [o.strip() for o in a.objetos.split(',')]
        try:
            detector.set_classes(clases)
        except TypeError:  # versiones de ultralytics que piden los embeddings de texto aparte
            detector.set_classes(clases, detector.get_text_pe(clases))
    if a.modo == 'caja':
        escuchar_ventas(caja, a.puerto_pos)
        print(f'ventas: POST http://127.0.0.1:{a.puerto_pos}/venta o tecla v', flush=True)
    ultimo, cap, n, objetos_zona, foto_visita = {}, None, 0, [], None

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
            n += 1
            # ponytail: lectura e inferencia en el mismo hilo; si la inferencia va más lenta que la
            # cámara se acumula retraso -> pasar a un hilo lector que guarde solo el último frame
            t = time.monotonic() if en_vivo else cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            r = modelo.track(img, persist=True, conf=a.conf, classes=[0], device=device, verbose=False)[0]
            frame = r.plot()
            zona = zona_px(zona_norm, img) if zona_norm else None

            conteo = None
            if detector is not None and n % CADA_N_OBJETOS == 0:
                ro = detector(img, conf=0.3, device=device, verbose=False)[0]
                objetos_zona = [(ro.names[int(c)], b) for c, b in zip(ro.boxes.cls.tolist(), ro.boxes.xyxy.tolist())
                                if en_zona(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2), zona)]
                conteo = Counter(e for e, _ in objetos_zona)
            for e, b in objetos_zona:
                cv2.rectangle(frame, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), VERDE, 1)
                cv2.putText(frame, e, (int(b[0]), int(b[1]) - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.4, VERDE, 1)

            en_la_zona = []
            if r.boxes.id is not None:
                for tid, box, kp in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.tolist(), r.keypoints.data.tolist()):
                    etiqueta = ''
                    if a.modo == 'caida':
                        post = postura(kp, box)
                        etiqueta = post or '?'
                        for ev in caida(tid, t, post, box):
                            alertar(ev, tid, frame, ultimo, a.nombre)
                    elif a.modo == 'robo':
                        if ocultamiento(tid, t, kp):
                            alertar('ocultamiento', tid, frame, ultimo, a.nombre)
                        if zona and munecas_en_zona(kp, zona):
                            en_la_zona.append(tid)
                            etiqueta = 'mano en zona'
                    else:
                        if munecas_en_zona(kp, zona):
                            etiqueta = 'mano en caja'
                        if caja(tid, t, kp, zona):
                            alertar('caja_sin_venta', tid, frame, ultimo, a.nombre)
                    cv2.putText(frame, f'#{tid} {etiqueta}', (int(box[0]), int(box[3]) + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, AMARILLO, 2)

            if zona:
                color = ROJO if en_la_zona else AMARILLO
                cv2.rectangle(frame, (int(zona[0]), int(zona[1])), (int(zona[2]), int(zona[3])), color, 2)
            if detector is not None:
                if en_la_zona:
                    foto_visita = frame.copy()  # la alerta muestra a quien metió la mano, no la zona vacía
                res = zona_obj(t, conteo, en_la_zona)
                if res:
                    faltan, quienes = res
                    alertar('producto_retirado', quienes, foto_visita if foto_visita is not None else frame,
                            ultimo, a.nombre, faltan=faltan)
            if not a.sin_ventana:
                cv2.imshow(f'{a.nombre} - {a.modo} (q salir{", v venta" if a.modo == "caja" else ""})', frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla == ord('q'):
                    return
                if tecla == ord('v') and a.modo == 'caja':
                    caja.venta(t)
                    print(json.dumps({'venta_registrada': time.strftime('%H:%M:%S')}), flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if cap is not None:
            cap.release()


if __name__ == '__main__':
    main()
