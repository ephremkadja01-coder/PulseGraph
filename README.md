# PulseGraph Vision

PulseGraph Vision detects potholes and road damage in Abidjan imagery. The trained road surface model is a YOLO11s checkpoint; `road_observer.py` combines it with a YOLO11n traffic detector and a lightweight color mask for flooding.

## Model

- Checkpoint: `models/vision/road_surface_v2.pt`
- Labels: one class, `pothole_damage`
- Training data: `Ryukijano/Pothole-detection-Yolov8` on Hugging Face Datasets
- Training entry point: `scripts/train_vision_v2.py`
- Training summary: `docs/vision_training.md`

## Install and train

Install the full development and training dependencies in `requirements-full.txt`, then run:

```bash
python scripts/train_vision_v2.py
```

The script downloads the dataset and YOLO11s starting weights when they are not cached. It uses CUDA when available, disables AMP for stable loss values, and writes the best checkpoint to `models/vision/road_surface_v2.pt`. On the NVIDIA T500, Ultralytics reduces the batch from 8 to 4 to fit in memory.

## Inference

```python
from pulsegraph.vision.road_observer import PulseRoadObserver

observer = PulseRoadObserver()
result = observer.analyze_frame("path/to/road-image.jpg")
```

Inference defaults to CPU to avoid unnecessary GPU and battery use. Set `PULSEGRAPH_VISION_DEVICE=0` to opt into CUDA explicitly. The observer expects `yolo11n.pt` in the repository root and uses the fine-tuned checkpoint above when available.

## Streamlit demo

For the Streamlit-only runtime, install `requirements.txt`. Deployment steps and model publication notes are in [`docs/deployment.md`](docs/deployment.md).

```bash
PULSEGRAPH_VISION_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 10 python -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`. The route map fills the screen, with a floating search panel for departure, destination, and route choices. The panel can be collapsed. Search covers the curated Abidjan directory and named roads and intersections in the local graph. It offers up to three distinct route options when available. The map's location control asks the browser to center on the device; browser location permission and a secure context are required. This is planned-route guidance only and does not track movement continuously.

## Repository contents

- `src/pulsegraph/vision/`: image inference and road observation
- `src/pulsegraph/routing/`: map matching and graph telemetry used by the observer
- `scripts/`: dataset preparation and training entry points
- `models/vision/`: model checkpoints
- `docs/vision_training.md`: training notes and metrics
