# CourtVision

Real-time tennis match analytics and win prediction platform. Ingests live video (RTSP/HLS/file/webcam), runs a computer-vision pipeline locally on Apple Silicon (MPS), and serves a live dashboard with rolling analytics and win-probability predictions.

Everything runs locally on macOS — no cloud dependencies.

## Monorepo layout

```
courtvision/
  backend/          FastAPI + CV pipeline + prediction services
  frontend/         React dashboard (Vite + Tailwind + Recharts)
  models/           Trained artifacts (momentum.json)
  scripts/          demo, validate, download-models, train-momentum
  src/courtvision/  Phase 1 batch CLI (still supported)
  config/           Batch pipeline YAML config
  protocol.md       WebSocket message schemas
  ASSUMPTIONS.md    Design assumptions
  docker-compose.yml  Redis only
  Makefile
```

## Prerequisites

```bash
# Node.js (if not installed — or use ~/.local/node from setup)
export PATH="$HOME/.local/node/bin:$PATH"

brew install ffmpeg redis libomp   # optional: Redis for full architecture
docker compose up -d redis         # or: make redis
```

Note: XGBoost requires `libomp` on macOS. If unavailable, `make train-momentum` falls back to sklearn LogisticRegression.

## Quick start

```bash
cd courtvision
uv sync
make download-models
make train-momentum
make test

# Terminal 1 — backend
make backend

# Terminal 2 — frontend
cd frontend && npm install && npm run dev
```

Open http://localhost:5173 — use **Stream** to start a session with `data/samples/clip30s.mp4`.

## API

| Endpoint | Description |
|----------|-------------|
| `GET /api/health` | Status, fps, queue depth |
| `GET /api/perf` | CV stage timing breakdown |
| `GET /api/stats` | Latest analytics + prediction |
| `POST /api/session/start` | `{ "source": "file", "url": "..." }` |
| `POST /api/session/stop` | Stop session |
| `POST /api/score/point` | `{ "player": "A" }` |
| `POST /api/calibrate` | Manual court corner homography |
| `WS /ws/live` | Analytics + predictions + rallies |
| `WS /ws/video` | Annotated JPEG frames (~10 fps) |

See [protocol.md](protocol.md) for message schemas.

## Architecture

```
Stream → Ingest (15 fps, bounded queue) → CV worker process (MPS)
       → Redis pub/sub → FastAPI WebSockets → React dashboard
```

**CV pipeline:** classical court homography (Hough + RANSAC), YOLOv8s detection, ByteTrack, YOLOv8s-pose, Kalman ball tracker, shot/rally analytics.

**Win prediction:** O'Malley-style Markov model (70%) + XGBoost momentum on CV features (30%), clamped ±12% from Markov baseline.

## Phase 1 batch CLI (legacy)

```bash
uv run courtvision analyze data/samples/clip30s.mp4 --output out/
uv run courtvision odds --p1-serve 0.65 --p2-serve 0.60 --best-of 3
```

## Scripts

```bash
make demo       # batch analyze sample video
make validate   # synthetic homography speed check
make test       # pytest (Markov, homography, ball tracker + Phase 1)
```

## Performance targets (M4, 16 GB)

- ≥12 fps @ 1280×720
- WS analytics latency <500 ms
- Memory <6 GB

Tune via env vars: `COURTVISION_INPUT_WIDTH=960`, `COURTVISION_YOLO_DETECT=yolov8n.pt`.

## License

MIT