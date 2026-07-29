# Parking Space Occupancy Detection

A local computer-vision prototype that classifies configured parking-space crops as empty or occupied and exposes the resulting state through OpenCV and a FastAPI dashboard.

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

```text
camera or video
      |
      v
configured parking polygons
      |
      v
space crops -> YOLO classifier -> stability debounce
                                   |
                  +----------------+----------------+
                  |                                 |
             OpenCV overlay                 FastAPI dashboard
                                             |
                                  WebSocket + MJPEG + SQLite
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
  --db \
  --no-show
```

## Docker

The Docker files are a local execution scaffold. Update the example source and model paths before running:

```bash
docker compose up --build
```

## Validation performed for this documentation pass

- Python source compiled successfully with `compileall`.
- Entry-point paths, command-line arguments, and documented endpoints were checked against the current source.
- Runtime help and end-to-end execution were not performed because the required Python dependencies are not installed in the audit environment.
- No end-to-end camera, trained-model, or dataset run was performed.

## Known limitations

- No automated test suite is committed.
- Dataset and trained weights are external.
- Parking polygons are camera-specific.
- Generalization to night, rain, glare, occlusion, or a new camera has not been established.
- The next-hour occupancy endpoint is a historical heuristic, not a validated forecasting model.
- Web endpoints have no authentication layer and are intended for a trusted local environment.
- Alert webhooks can transmit event data; configure them only for an authorized destination.

## License status

No open-source license is declared in this repository. Dataset and pretrained-model terms remain separate from the repository's source-code status.
