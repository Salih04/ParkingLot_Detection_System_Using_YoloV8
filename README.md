# Parking Space Occupancy Detection

A local computer-vision prototype. You mark parking spaces as polygons on a camera view, a YOLOv8 classifier decides for each crop whether the space is empty or occupied, and a FastAPI dashboard shows the result live. It is a prototype and has not been tested on a real parking lot.

**Maturity:** Functional prototype

**Dataset format:** CNRPark+EXT patch classification

**Model family:** Ultralytics YOLO classification

## What is implemented

- CNRPark/CNR-EXT dataset conversion to YOLO classification folders
- YOLO classification training and evaluation commands
- Image, video, webcam, and RTSP/RTMP sources
- Per-space polygon crops with configurable confidence handling
- Debounced occupancy state, timers, CSV events, and optional SQLite storage
- FastAPI dashboard with MJPEG streams and WebSocket updates
- Browser and OpenCV polygon editors
- Multi-camera configuration, alerts, exports, and Docker files

## Architecture

```mermaid
flowchart TD
    S["Camera, video<br/>or image"] --> P["Configured<br/>parking polygons"]
    P --> C["Space crops"]
    C --> M["YOLO classifier"]
    M --> D["Stability<br/>debounce"]
    D --> O["OpenCV<br/>overlay"]
    D --> W["FastAPI<br/>dashboard,<br/>WebSocket,<br/>MJPEG, SQLite"]
```

CNRPark+EXT contains pre-cropped parking-space images rather than full-frame bounding-box annotations. The repository therefore trains a crop classifier; a live camera still requires polygons configured for that camera angle.

## Repository structure

```text
parking_space_occupancy_cnrpark/
├── main.py
├── train.py
├── prepare_dataset.py
├── evaluate.py
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── config/
├── src/
└── templates/
```

## External inputs

The repository does not include:

- the CNRPark+EXT dataset;
- a trained site-specific classifier;
- production camera credentials or streams;
- a validated real-world deployment configuration.

Obtain the dataset under its own terms, train a model, and supply local video/camera inputs. Keep RTSP credentials and webhook URLs outside committed configuration.

## Setup

```bash
cd parking_space_occupancy_cnrpark
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Prepare the dataset

```bash
python prepare_dataset.py \
  --raw-dir /path/to/CNRPark+EXT \
  --output-dir data/processed/cnrpark_yolo_cls \
  --train-ratio 0.70 \
  --val-ratio 0.15 \
  --test-ratio 0.15 \
  --seed 42
```

The converter supports the folder labels used by CNRPark patches and the `LABELS/all.txt` form used by CNR-EXT patches.

## Train and evaluate

```bash
python train.py \
  --data data/processed/cnrpark_yolo_cls \
  --model yolov8n-cls.pt \
  --epochs 50 \
  --imgsz 128 \
  --batch 32 \
  --project runs/classify \
  --name cnrpark_yolov8n_cls
```

Inspect the evaluation CLI before running it against the generated test split and trained weights:

```bash
python evaluate.py --help
```

No accuracy, latency, or production-readiness result is claimed here because this repository does not include a reproduced evaluation report or a representative site deployment.

## Configure parking spaces

Start with the OpenCV editor:

```bash
python main.py --source /path/to/video.mp4 --edit-spaces
```

Or start the web interface, then open `http://localhost:8080/editor`:

```bash
python main.py \
  --source /path/to/video.mp4 \
  --model /path/to/best.pt \
  --web \
  --web-host 127.0.0.1 \
  --db \
  --loop
```

The default dashboard is at `http://localhost:8080/`; analytics are at `/analytics`.

## Multi-camera mode

After replacing the example paths in `config/cameras.json`:

```bash
python main.py \
  --cameras config/cameras.json \
  --model /path/to/best.pt \
  --web \
  --web-host 127.0.0.1 \
  --db \
  --no-show
```

## Docker

The Docker files are a local execution scaffold. Update the example source and model paths before running:

```bash
docker compose up --build
```

## What I ran

I ran these on 27 December 2026 on a CPU with Python 3.12, ultralytics 8.4.262, OpenCV 5.1.0 and FastAPI 0.168.5. The data was synthetic: 120 generated images of plain gray patches, half with a dark rectangle standing in for a car. This only shows that the commands run. It says nothing about accuracy.

- `compileall` finished without errors, and `main.py --help` and `evaluate.py --help` print their options.
- `prepare_dataset.py` read the generated patches (folders named `free` and `busy`) and wrote a 70/15/15 split with both labels in every split.
- `train.py` trained `yolov8n-cls.yaml` from scratch for 3 epochs on that split and wrote `best.pt`. `evaluate.py` then printed precision, recall, F1 and a confusion matrix. I do not report those numbers, because a 3-epoch model on generated images means nothing.
- `main.py` ran with one image source, four polygons and `--web --db`. These endpoints returned HTTP 200: `/`, `/analytics`, `/editor`, `/api/health`, `/api/status`, `/api/spaces`, `/api/analytics` and `/api/cameras`. `/stream` served `multipart/x-mixed-replace`. All four spaces showed `UNKNOWN`, because the weak model stayed below the default `--cls-conf` of 0.50.

I did **not** run: the real CNRPark+EXT dataset, pretrained weights, video, webcam, RTSP or RTMP sources, `--cameras`, the polygon editors, alerts, exports or Docker.

## Known limitations

- No automated test suite is committed.
- Dataset and trained weights are external.
- Parking polygons are camera-specific.
- Generalization to night, rain, glare, occlusion, or a new camera has not been established.
- The next-hour occupancy endpoint is a historical heuristic, not a validated forecasting model.
- Web endpoints have no authentication layer and are intended for a trusted local environment. The server listens on all interfaces by default (`--web-host 0.0.0.0`), so pass `--web-host 127.0.0.1` unless you want other machines to reach it.
- Alert webhooks can transmit event data; configure them only for an authorized destination.

## License status

No open-source license is declared in this repository. Dataset and pretrained-model terms remain separate from the repository's source-code status.

## Context

Solo personal project, June to July 2026.
