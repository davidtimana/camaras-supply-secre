"""Busca cámaras V380 (RTSP :554) en la red local y guarda una foto de cada una en camaras/.

  CAMARA_CLAVES='clave1,clave2' uv run buscar_camaras.py

Las claves van por variable de entorno, nunca en el código. Ojo: muchas V380 entregan video sin
validar la clave; si funciona con cualquiera, la cámara está abierta a toda la red.
"""
import os
import socket
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault('OPENCV_FFMPEG_CAPTURE_OPTIONS', 'rtsp_transport;tcp|stimeout;5000000')
import cv2

RUTAS = ['live/ch00_1', 'live/ch00_0', 'onvif1']  # V380: ch00_1 = substream (la que respondió en casa)
SALIDA = Path(__file__).resolve().parent / 'camaras'


def red_local():
    ip = subprocess.run(['ipconfig', 'getifaddr', 'en0'], capture_output=True, text=True).stdout.strip()
    if not ip:  # Linux / otra interfaz
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))  # no envía nada: solo elige la interfaz de salida
        ip = s.getsockname()[0]
    return ip.rsplit('.', 1)[0]


def abierto(ip, puerto=554):
    try:
        with socket.create_connection((ip, puerto), timeout=0.8):
            return ip
    except OSError:
        return None


def foto(url):
    cap = cv2.VideoCapture(url)
    ok, img = False, None
    for _ in range(5):
        ok, img = cap.read()
    cap.release()
    return img if ok else None


def main():
    claves = [c for c in os.environ.get('CAMARA_CLAVES', '').split(',') if c] or ['']
    red = red_local()
    print(f'buscando en {red}.0/24 ...', flush=True)
    with ThreadPoolExecutor(64) as ex:
        ips = [ip for ip in ex.map(abierto, (f'{red}.{i}' for i in range(1, 255))) if ip]
    print(f'RTSP abierto en: {ips or "ninguna"}', flush=True)
    SALIDA.mkdir(exist_ok=True)
    for ip in ips:
        for ruta in RUTAS:
            hallada = None
            for clave in claves:
                img = foto(f'rtsp://admin:{clave}@{ip}:554/{ruta}')
                if img is not None:
                    hallada = (clave, img)
                    break
            if hallada:
                clave, img = hallada
                archivo = SALIDA / f"{ip.replace('.', '-')}.jpg"
                cv2.imwrite(str(archivo), img)
                sin_auth = foto(f'rtsp://{ip}:554/{ruta}') is not None
                print(f'OK {ip} /{ruta} {img.shape[1]}x{img.shape[0]} clave=#{claves.index(clave) + 1}'
                      f'{"  ⚠ entrega video SIN clave" if sin_auth else ""} -> {archivo.name}', flush=True)
                break
        else:
            print(f'-- {ip}: RTSP abierto pero sin video en {RUTAS}', flush=True)


if __name__ == '__main__':
    main()
