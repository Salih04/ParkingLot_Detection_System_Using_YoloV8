# Parking Space Occupancy Detection System

Production-ready parking lot monitoring platform using **YOLOv8 classification** trained on **CNRPark+EXT**, with a real-time web dashboard, multi-camera support, analytics, alerts, and a browser-based space editor.

---

## Why Classification (Not Vehicle Detection)?

CNRPark+EXT is a **patch classification dataset** — each image is a pre-cropped photo of a single parking space, labeled EMPTY or OCCUPIED. There are no bounding box annotations. Correct approach:

```
Full frame → crop parking space polygons → classify each crop → stability debounce → visualize
```

More accurate and 10× faster than running a full-frame vehicle detector.

---

## Features

### Core
- YOLOv8 classification model (CNRPark+EXT trained, `yolov8n-cls` / `yolov8s-cls`)
- Image, video, webcam, and RTSP/RTMP stream input
- Two-threaded pipeline (FrameGrabber + InferenceWorker) with frame-drop protection
- Stable-frame debounce — no flickering
- Per-space HH:MM:SS occupancy timers
- Live OpenCV HUD
- CSV event log

### Web Dashboard
- FastAPI + uvicorn server (`--web`)
- Live MJPEG video stream at `/stream`
- Real-time WebSocket updates (occupancy, events, alerts)
- Dark-theme dashboard with zone-grouped space grid
- Occupancy bar chart (last 60 s)
- Alert toast notifications
- PWA — installable on mobile/desktop

### Analytics
- SQLite event database (`--db`) — WAL mode, thread-safe
- Analytics deep-dive page at `/analytics`
- Utilization rates, avg park duration, hourly heatmap (7-day avg)
- Next-hour occupancy prediction from historical data
- Export events as CSV or JSON (`/api/export/csv`, `/api/export/json`)

### Multi-camera
- `--cameras config/cameras.json` — run N cameras with one command
- Per-camera MJPEG streams at `/stream/{cam_id}`
- Tabbed dashboard — click to switch cameras
- All cameras share one YOLOv8 model instance

### Space Editor
- **OpenCV editor**: `python main.py --source video.mp4 --edit-spaces`
- **Browser editor**: `http://localhost:8080/editor` — draw polygons directly on the live feed, drag vertices, rename, save without restarting

### Alerts
- `config/alerts.json` — configurable thresholds
- Alert types: lot full (% threshold), lot empty, overstay (per-space time limit)
- Cooldown-based de-duplication (no spam)
- Webhook POST to any HTTP endpoint (Slack, PagerDuty, custom)

### Other
- Reserved spaces — blue color, marked in `parking_spaces.json`
- Keyframe saving on every status change (`runs/events/`)
- AI space auto-detection from live frame (`/api/detect-spaces`)
- Zone grouping (A01/A02 → Zone A) in dashboard
- Docker support (`docker compose up`)

---

## Folder Structure

```
parking_space_occupancy_cnrpark/
├── main.py                     # Main pipeline + CLI
├── train.py                    # YOLOv8 training script
├── prepare_dataset.py          # Dataset preparation
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
│
├── config/
│   ├── parking_spaces.json     # Space polygon definitions
│   ├── cameras.json            # Multi-camera config
│   └── alerts.json             # Alert thresholds + webhooks
│
├── templates/
│   ├── index.html              # Main dashboard
│   ├── analytics.html          # Analytics deep-dive
│   └── editor.html             # Browser polygon editor
│
├── src/
│   ├── camera_hub.py           # CameraHub + WebState (multi-cam)
│   ├── web_server.py           # FastAPI app + all endpoints
│   ├── pipeline.py             # Threaded inference pipeline
│   ├── database.py             # SQLite analytics engine
│   ├── alerts.py               # Alert engine
│   ├── space_detector.py       # CV-based auto space detection
│   ├── classifier.py           # YOLOv8 classifier wrapper
│   ├── parking_space.py        # Data model + JSON I/O
│   ├── polygon_cropper.py      # Frame crop logic
│   ├── occupancy_manager.py    # Debounce + state machine
│   ├── timer_manager.py        # Duration tracking
│   ├── logger_manager.py       # CSV event logging
│   ├── visualizer.py           # OpenCV drawing
│   ├── video_source.py         # Image/video/webcam/RTSP abstraction
│   ├── polygon_editor.py       # OpenCV interactive editor
│   └── utils.py                # Shared utilities
│
├── logs/
│   ├── parking_events.csv      # CSV log (auto-created)
│   └── parking.db              # SQLite DB (with --db)
│
└── runs/
    └── events/                 # Keyframe JPEGs on status changes
```

---

## Installation

```bash
conda activate parking-yolo
pip install -r requirements.txt
python -m pip install fastapi "uvicorn[standard]"   # for web dashboard
```

**requirements.txt**: `ultralytics`, `opencv-python`, `numpy`, `pandas`, `fastapi`, `uvicorn[standard]`

---

## Step 1 — Prepare Dataset

```bash
python prepare_dataset.py \
    --raw-dir /path/to/CNRPark+EXT \
    --output-dir data/processed/cnrpark_yolo_cls \
    --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15 \
    --seed 42
```

Handles both sub-formats automatically:
- `CNRPark-Patches-150x150` — labels from folder names (`busy`/`free`)
- `CNR-EXT-Patches-150x150` — labels from `LABELS/all.txt` (0/1)

---

## Step 2 — Train

```bash
# Fast (nano) — default
python train.py \
    --data data/processed/cnrpark_yolo_cls \
    --model yolov8n-cls.pt \
    --epochs 50 --imgsz 128 --batch 32 \
    --project runs/classify --name cnrpark_yolov8n_cls

# Better accuracy (small) — recommended for production
python train.py \
    --data data/processed/cnrpark_yolo_cls \
    --model yolov8s-cls.pt \
    --epochs 100 --imgsz 128 --batch 64 \
    --project runs/classify --name cnrpark_yolov8s_cls
```

Best model: `runs/classify/<name>/weights/best.pt`


## Step 3 — Define Parking Spaces

### Option A — Browser editor (recommended)

Start the system with `--web`, then open:

```
http://localhost:8080/editor
```

Draw polygons directly on the live feed:
- **Click** — add point
- **Double-click / Enter** — close polygon
- **Drag vertex** — adjust
- **Double-click space ID in list** — rename
- **Save** — writes `config/parking_spaces.json` instantly

### Option B — OpenCV editor

```bash
python main.py --source parking.mp4 --edit-spaces
python main.py --source 0 --edit-spaces    # webcam
```

| Key | Action |
|-----|--------|
| Click | Add point |
| Enter | Confirm polygon |
| Backspace | Remove last point |
| R | Reset current polygon |
| S | Save all to JSON |
| Q | Quit |

---

## Step 4 — Run

### Standard (single camera, with web dashboard)

```bash
python main.py \
  --source car-parking-detection/park1.mp4 \
  --model ./runs/classify/runs/classify/cnrpark_yolov8n_cls/weights/best.pt \
  --web \
  --db \
  --loop
```

Open: `http://localhost:8080` · Analytics: `http://localhost:8080/analytics` · Editor: `http://localhost:8080/editor`

### Headless (server / Raspberry Pi)

```bash
python main.py \
    --source rtsp://192.168.1.100/stream \
    --model models/best.pt \
    --web --db --no-show
```

### Multi-camera

Edit `config/cameras.json`, then:

```bash
python main.py \
    --cameras config/cameras.json \
    --model models/best.pt \
    --web --db --no-show
```

### Docker

```bash
docker compose up --build
```

Default command runs video file in loop. Edit `docker-compose.yml` to change source/model.

---

## cameras.json Format

```json
{
  "cameras": [
    {
      "id": "cam1",
      "name": "North Lot",
      "source": "videos/north.mp4",
      "spaces": "config/north_spaces.json",
      "loop": true
    },
    {
      "id": "cam2",
      "name": "South Entrance",
      "source": "rtsp://192.168.1.100/stream",
      "spaces": "config/south_spaces.json",
      "loop": false
    }
  ]
}
```

Each camera can have its own spaces file. All cameras share the same YOLOv8 model.

---

## parking_spaces.json Format

```json
{
  "spaces": [
    {
      "id": "A01",
      "polygon": [[120, 220], [260, 220], [270, 360], [110, 360]]
    },
    {
      "id": "A02",
      "polygon": [[280, 220], [420, 220], [430, 360], [270, 360]],
      "reserved": true
    }
  ]
}
```

- `id`: unique identifier — prefix letter groups into zones (A01/A02 → Zone A)
- `polygon`: `[x, y]` pixel coords, minimum 3 points
- `reserved`: optional, shows space in blue, excluded from occupancy stats

---

## alerts.json Format

```json
{
  "enabled": true,
  "lot_full_pct": 90.0,
  "overstay_hours": 2.0,
  "cooldown_seconds": 300,
  "webhooks": {
    "lot_full": "https://hooks.slack.com/your-webhook",
    "lot_empty": "",
    "overstay": "",
    "any_alert": ""
  }
}
```

Webhooks receive a JSON POST body: `{"type": "lot_full", "message": "...", "space_id": null}`.

---

## CLI Reference

| Argument | Default | Description |
|----------|---------|-------------|
| `--source` | — | Image/video/webcam/RTSP (mutually exclusive with `--cameras`) |
| `--cameras` | — | Path to cameras.json for multi-camera mode |
| `--model` | `models/best.pt` | YOLOv8 `.pt` model path |
| `--spaces` | `config/parking_spaces.json` | Spaces config |
| `--cls-conf` | `0.50` | Min classifier confidence |
| `--stable-frames` | `5` | Frames to confirm status change |
| `--crop-mode` | `bbox` | `bbox` or `warp` |
| `--unknown-policy` | `keep_previous` | `keep_previous` / `treat_empty` / `treat_unknown` |
| `--show` | off | Show OpenCV window |
| `--no-show` | off | Force headless (override `--show`) |
| `--save-output` | off | Save annotated output to `runs/` |
| `--edit-spaces` | off | Open OpenCV polygon editor |
| `--log-file` | `logs/parking_events.csv` | CSV log path |
| `--db` | off | Enable SQLite analytics database |
| `--web` | off | Start web dashboard server |
| `--web-port` | `8080` | Web server port |
| `--web-host` | `0.0.0.0` | Web server bind address |
| `--snapshot-interval` | `5.0` | Seconds between DB occupancy snapshots |
| `--loop` | off | Loop video file indefinitely |
| `--device` | auto | Compute device: `mps`, `cpu`, `0` (CUDA) |
| `--debug` | off | Enable debug logging |

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/` | Main dashboard HTML |
| `GET` | `/analytics` | Analytics deep-dive page |
| `GET` | `/editor` | Browser polygon editor |
| `GET` | `/stream` | MJPEG stream (first camera) |
| `GET` | `/stream/{cam_id}` | MJPEG stream for specific camera |
| `WS` | `/ws` | WebSocket — live updates (all cameras) |
| `GET` | `/api/cameras` | List registered cameras |
| `GET` | `/api/status` | Current occupancy (`?cam=id` for specific) |
| `GET` | `/api/events` | Recent events (`?limit=50`) |
| `GET` | `/api/analytics` | Full analytics summary |
| `GET` | `/api/analytics/hourly` | Hourly breakdown (`?days=7`) |
| `GET` | `/api/predictions` | Next-hour occupancy forecast |
| `GET` | `/api/spaces` | Read parking_spaces.json |
| `POST` | `/api/spaces` | Save spaces from browser editor |
| `GET` | `/api/detect-spaces` | AI-detected space polygons from live frame |
| `GET` | `/api/export/csv` | Download events as CSV (`?hours=24`) |
| `GET` | `/api/export/json` | Download events as JSON |
| `GET` | `/api/health` | Liveness check |

---

## Debounce / Stability

Status changes confirmed only after `--stable-frames` consecutive frames agree:

```
Frame 1-4: → OCCUPIED  (candidate, yellow overlay)
Frame 5:   → OCCUPIED  ✓ CONFIRMED — timer resets, event logged
```

Pending state shown in yellow. UNKNOWN results handled per `--unknown-policy`.

---

## Timer System

- Each space tracks duration in current **confirmed** status
- Resets on confirmed change
- Displayed as `HH:MM:SS` in OpenCV overlay and web dashboard
- Real wall-clock time (not frame count)

---

## CSV Log Format

`logs/parking_events.csv`:

```
timestamp,space_id,previous_status,new_status,duration_seconds,duration_hhmmss,confidence
2026-05-31 18:42:10,A01,EMPTY,OCCUPIED,523.0,00:08:43,0.9400
2026-05-31 18:55:33,A01,OCCUPIED,EMPTY,793.0,00:13:13,0.8812
```

Only confirmed changes are logged. `duration_*` = time spent in `previous_status`.

---

## Visualization

Space overlay: `A01 OCC 00:03:25 94%`

| Color | Meaning |
|-------|---------|
| Green | EMPTY |
| Red | OCCUPIED |
| Yellow | Pending (transitioning) |
| Blue | Reserved |
| Gray | UNKNOWN |

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `Model not found: models/best.pt` | Pass full model path: `--model runs/classify/.../best.pt` |
| `Parking spaces config not found` | Run `--edit-spaces` or open `/editor` in browser |
| `fastapi and uvicorn required` | `python -m pip install fastapi "uvicorn[standard]"` |
| Video loops too fast | Video FPS throttle is auto-applied for video files. For webcam no throttle needed |
| Flickering | Increase `--stable-frames` (try `10`) |
| Too many UNKNOWNs | Lower `--cls-conf 0.30` |
| False positives at space edges | Redraw tighter polygons in `/editor` |
| Black crops | Check polygon coords match video resolution |
| MPS not used | Pass `--device mps` explicitly |
| Web dashboard frozen | MJPEG stall watchdog auto-reloads stream every 8 s |

---

## Limitations

- Parking space polygons must be defined per camera angle (use the browser editor)
- Model accuracy degrades in heavy rain, night, or extreme glare — fine-tune on site-specific data
- Perspective warp crop mode (`--crop-mode warp`) requires exactly 4-point polygons
- Overstay detection uses wall-clock time, not actual entry timestamp (no license plate reader)
