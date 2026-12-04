# camaras-supply-secre

Proof of concept: **regular WiFi cameras (RTSP) + pose estimation → real-time alerts**, no special hardware.

- **Falls** for [La Secre](https://www.lasecre.app): a person goes from standing to the floor and stays there.
- **Theft signals** for [SupplyAI](https://www.supplyai.app) retail customers: concealment gestures, product removed from a shelf zone, and cash-drawer access with no sale registered in the POS.

▶️ **Live demo:** [Hugging Face Space](https://huggingface.co/spaces/dtimana/fall-detection-pose) (upload a photo or video)
📝 **Write-up:** [I tested 10 pose-estimation models to detect falls with a cheap WiFi camera](https://dev.to/davidtimana/i-tested-10-pose-estimation-models-to-detect-falls-with-a-cheap-wifi-camera-26cf) · [en español](https://www.flexe.vip/es/blog/deteccion-de-caidas-con-camaras-wifi-comparativa-modelos-pose)

> Code and comments are in Spanish.

## How it works

```
RTSP camera ──► YOLO pose + tracking ──► rules over 17 COCO keypoints ──► alert
                (Ultralytics)            (reglas.py, no dependencies)     JSON line + snapshot + optional webhook
```

| Mode | Alert | Rule |
|---|---|---|
| `caida` | `caida` | Torso angle, box aspect ratio and visible torso length say "on the floor" for 2 s after "standing" |
| `robo` | `ocultamiento` | A hand reaches out and, within 3 s, stays at a pocket, waistband or the torso (measured in torso units) |
| `robo` + `--zona` | `producto_retirado` | YOLOE (open vocabulary) counts objects in a zone before and after someone reaches in |
| `caja` | `caja_sin_venta` | A hand in the cash-drawer zone with no sale in the last 30 s (the POS calls `POST /venta`) |

Theft alerts are meant to flag a clip for review, not to accuse anyone.

## Model benchmark

10 pose models and 4 object detectors compared on a high-mounted 640×368 V380 camera: [bench/RESULTADOS.md](bench/RESULTADOS.md). Summary:

| Model | License | ms/frame (Apple M-series) | Confidence, person lying down |
|---|---|---|---|
| yolo11m-pose | AGPL | 42 | 0.89 |
| yolo26m-pose | AGPL | 43 | 0.61 |
| RT-DETR + ViTPose-b | Apache-2.0 | 298 | 0.87 |
| MediaPipe heavy | Apache-2.0 | 333 | 0.98 (but found 1 of 4 people in a street scene) |

## Run it

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv run poc.py --modo caida --fuente video.mp4        # or --fuente 0 for the webcam
uv run --env-file .env.sala poc.py --marcar-zona     # draw a zone, copy ZONA=... into the .env
uv run --env-file .env.sala poc.py --modo robo
uv run --env-file .env.sala poc.py --modo caja
uv run python test_reglas.py                         # rule tests, no model needed
uv run --group bench python bench/comparar.py        # model benchmark
```

One `.env.<camera>` file per camera (git-ignored):

```bash
CAMARA_URL=rtsp://user:password@192.168.1.50:554/live/ch00_1
CAMARA_NOMBRE=sala
ZONA=0.1,0.5,0.4,0.9            # optional, fractions of the frame
ALERTA_WEBHOOK=https://...      # optional
```

`buscar_camaras.py` finds V380 cameras on the local network and saves a snapshot of each. Many V380 cameras serve video without checking the password; if any password works, the camera is open to the whole network.

## Limitations

- The benchmark uses 3 images: indicative, not statistical. Next step: 20–30 acted clips (falls, sitting, crouching, lying in bed) to measure hits and false alarms.
- "On the floor" is a hand-tuned rule calibrated for one camera. Crouching toward the camera can look like lying down.
- Ultralytics models are AGPL-3.0. A closed product needs their Enterprise license or the Apache-2.0 route (RT-DETR + ViTPose, Grounding DINO).
