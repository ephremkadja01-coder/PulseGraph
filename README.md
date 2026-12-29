# PulseGraph

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Hugging Face](https://img.shields.io/badge/🤗_Hugging_Face-Road_Observer-FFD21E)](https://huggingface.co/Ephrem-dev01/pulsegraph-road-surface-v2)
[![Last commit](https://img.shields.io/github/last-commit/ephremkadja01-coder/PulseGraph?logo=github)](https://github.com/ephremkadja01-coder/PulseGraph/commits/main)

PulseGraph's main objective is a reusable machine-learning route-optimization component that combines road-graph algorithms with computer-vision observations to help applications choose routes that are less exposed to delay and road hazards. A developer should be able to integrate the routing component into their own product through a stable Python API or service API.

The Streamlit map is a demonstration interface for that work; it is not the product's core. The current repository contains graph routing, a traffic-speed model, and a separate image observer, but the end-to-end connection from a camera observation to a learned edge-delay estimate and a changed route is still under development. This README separates the target system from what the code currently does.

> **Current scope:** the Streamlit app plans routes on a local Abidjan road graph. It does not continuously track a vehicle or guarantee live traffic conditions. Browser geolocation is used only when the driver chooses the map's location control.

## Contents

- [What PulseGraph does](#what-pulsegraph-does)
- [Core objective and current status](#core-objective-and-current-status)
- [Route intelligence architecture](docs/route_intelligence_architecture.md)
- [System layout](#system-layout)
- [Models and data](#models-and-data)
- [Abidjan traffic data pipeline](docs/abidjan_traffic_data.md)
- [Run the Streamlit map](#run-the-streamlit-map)
- [Use the vision observer](#use-the-vision-observer)
- [Run the API](#run-the-api)
- [Train the models](#train-the-models)
- [API reference](#api-reference)
- [Repository map](#repository-map)
- [Validation and limitations](#validation-and-limitations)
- [Deployment](#deployment)
- [Licensing and data attribution](#licensing-and-data-attribution)

## Core objective and current status

The intended product takes a directed road graph, a trip request, and time-stamped observations, then returns route alternatives with estimated duration and clear reasons for the selected route. Vision should add useful road evidence to the graph; graph search should use that evidence only after it has been associated with a specific road segment and its freshness and confidence have been considered.

| Capability | Current repository state | Target for the reusable product |
| --- | --- | --- |
| Graph route search | Implemented with time-dependent A* and route-risk costs | Stable callable interface with documented graph and cost schemas |
| Computer vision | Image observer detects one custom road-damage class plus generic COCO road users | Convert timestamped, geolocated detections into validated road-segment observations |
| Traffic prediction | Abidjan GTFS route exposure is mapped to local road edges; local TomTom probe collection and a guarded T500 training pipeline are ready. No Abidjan speed model is trained yet because no local speed history/key is available. | Validate corridor and edge ETA forecasts on continuously collected Abidjan traffic data |
| Vision and graph fusion | `PulseGraphRouter.plan_routes(...)` and `POST /api/route/vision-aware` accept timestamped, geolocated observations and use them as confidence- and age-weighted edge penalties | Replace the current generic penalty with a calibrated edge-delay model and publish its evaluation |
| Integration by other developers | An in-tree Python façade and FastAPI endpoint exist | Publish a versioned standalone package, stable schemas, and integration examples |
| User interface | Streamlit route-planning demo | Keep as a reference client for the reusable route service |

The current public Hugging Face repository contains the vision checkpoints only. It is a component of PulseGraph, not yet a separately trained end-to-end graph-and-vision route model. A host application must attach capture time, GPS, and optionally heading to detections. The router can map these observations to directed edges and apply bounded penalties; an unconfirmed pothole cannot block a road. A still image by itself supplies no GPS or physical distance.

### Intended developer-facing contract

The current Python façade accepts a graph, trip context, and optional observations in a documented shape, and returns ranked route alternatives plus an observation-fusion summary:

```python
from datetime import datetime, timezone
from pulsegraph.routing.vision_route_optimizer import PulseGraphRouter

# road_graph is a directed networkx.MultiDiGraph loaded by the host application.
router = PulseGraphRouter(road_graph)
road_observations = [{
    "observation_id": "camera-42-frame-108",
    "captured_at": datetime.now(timezone.utc),
    "lat": 5.3380,
    "lon": -4.0110,
    "heading_deg": 90.0,
    "class_name": "pothole_damage",
    "confidence": 0.87,
    "confirmed": False,
}]
result = router.plan_routes(
    origin={"lat": 5.3265, "lon": -4.0205},
    destination={"lat": 5.3496, "lon": -3.9786},
    departure_hour=17,
    observations=road_observations,
)
```

Each vision observation needs trustworthy capture time and location, and ideally camera heading or a device-to-road projection. The integration should map it to a directed road edge, expire stale reports, combine corroborating reports, and then adjust an estimated edge cost. A box in an unlocated still image cannot safely identify which road to penalize.

## What PulseGraph does today

### Route planning and map search

The Streamlit interface displays a full-screen Folium map centered on Abidjan. The searchable panel accepts known places, named roads, and named intersections from the local graph. It can calculate route alternatives, show route instructions, let the user choose a vehicle and weather profile, and ask the browser to center the map on the current position.

The route planner uses a directed road graph, time-dependent edge costs, route-risk penalties, and user-selected constraints. It can account for vehicle profile, departure hour, weather scenario, toll avoidance, road-condition preferences, and supplied hazard penalties. The browser map uses external map tiles, so a network connection is required to render the basemap.

### Traffic-speed forecasting

The old `models/pulse_stgcn.pt` and `data/raw/metr_la.npz` were trained on Los Angeles sensors and are deliberately excluded from Abidjan route inference. The current route prior combines hour-of-day and weather heuristics with local road structure and a bounded exposure feature derived from the 2021 Abidjan GTFS. That GTFS includes mapped gbaka and woro-woro routes and stops, but it is not a speed or congestion label. TomTom probes can be collected into `data/raw/abidjan_traffic_probes.csv` when `TOMTOM_API_KEY` is configured and `/api/telemetry/sync-external` is called. A Quadro T500 training script refuses CPU fallback and refuses to train until at least 14 days of complete local observations exist. The route layer still needs a calibrated Abidjan model and an automated probe collection schedule before it can claim live prediction.

### Road observation from images

`PulseRoadObserver` combines three signals:

1. `road_surface_v2.pt`, a fine-tuned YOLO11s checkpoint for the single class `pothole_damage`.
2. `yolo11n.pt`, a general COCO detector used for people, bicycles, cars, motorcycles, buses, and trucks.
3. An OpenCV color heuristic that emits `water_candidate` boxes for some image regions. This is not a learned flood detector.

The output contains detections, counts, bounding boxes, confidence values when available, evidence labels, and an annotated RGB image. The observer marks pothole or water candidates for review and sets `route_change_allowed` to `False`. A single image does not establish GPS, physical size, depth, lane, object motion, or a safe maneuver.

## System layout

```mermaid
flowchart LR
    UI[Streamlit map and search] --> ROUTE[Time-dependent route planner]
    GRAPH[Abidjan road graph] --> ROUTE
    CONTEXT[Hour, weather, Abidjan transit exposure] --> ROUTE
    HAZ[Hazards and telemetry] --> ROUTE
    IMG[Road image] --> OBS[PulseRoadObserver]
    SURF[Fine-tuned pothole detector] --> OBS
    COCO[COCO traffic detector] --> OBS
    HSV[Water-candidate color heuristic] --> OBS
    OBS --> REVIEW[Human review]
    API[FastAPI endpoints] --> ROUTE
```

The vision observer and route planner are separate modules. The current Streamlit app imports the route planner; it does not load the YOLO checkpoints or accept road images.

## Models and data

| Asset | Role | Notes |
| --- | --- | --- |
| `models/vision/road_surface_v2.pt` | Detect candidate pothole damage | YOLO11s; one trained class, `pothole_damage` |
| `yolo11n.pt` | Detect common traffic objects | Generic COCO classes; not fine-tuned for Abidjan |
| `models/pulse_stgcn.pt` | Forecast traffic speeds | STGCN; trained using the METR-LA tensor |
| `data/interim/abidjan_strongly_connected.graphml` | Routing and map search | Local directed Abidjan road graph, about 76 MiB |
| `data/raw/metr_la.npz` | STGCN input data | METR-LA speed and adjacency arrays |
| `data/raw/abidjan_transport/abidjan_gtfs_2021.zip` | Local transport structure | 2021 GTFS with formal and informal lines, stops, routes and schedules; ODbL 1.0 |
| `data/processed/abidjan_transit_edge_features.json` | Abidjan route context | 8,067 directed road edges with mapped informal-route and stop exposure |
| `data/raw/abidjan_traffic_probes.csv` | Future local traffic training data | Created by TomTom sync; currently absent until a key and collection are configured |
| `data/processed/scaler_stats.json` | STGCN normalization | Used to normalize and denormalize speed data |
| `data/processed/centrality_report.json` | Route-risk features | Precomputed graph centrality values |

The road-observer weights are published at [Ephrem-dev01/pulsegraph-road-surface-v2](https://huggingface.co/Ephrem-dev01/pulsegraph-road-surface-v2). The model card there documents the two vision checkpoints, training split, validation metrics, source attribution, and inference limits.

The graph file is required at the path shown above. Do not remove it from a deployment unless the app is changed to download or provision the graph another way. A cold start loads the graph and builds search and routing indexes in memory.

## Run the Streamlit map

Use Python 3.10 or later. Python 3.12 is a practical target for Streamlit Community Cloud. On Linux, create a virtual environment and install only the app runtime requirements:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start Streamlit with CPU-friendly thread settings:

```bash
PULSEGRAPH_VISION_DEVICE=cpu \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
nice -n 10 python -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501`. The route panel can be collapsed. Search includes the curated Abidjan place directory and named roads and intersections extracted from the graph. Location centering requires browser permission and a secure context such as HTTPS when accessed remotely.

The app does not require API keys. It relies on the checked-in graph and traffic assets and on browser access to the map tile provider.

## Use the vision observer

Install the complete inference and development dependencies:

```bash
python -m pip install -r requirements-full.txt
```

Download the public model files from Hugging Face and place them at the paths expected by the observer:

```python
from pathlib import Path
import shutil

from huggingface_hub import snapshot_download

repo = Path(snapshot_download(
    repo_id="Ephrem-dev01/pulsegraph-road-surface-v2",
    repo_type="model",
))
Path("models/vision").mkdir(parents=True, exist_ok=True)
shutil.copy2(repo / "road_surface_v2.pt", "models/vision/road_surface_v2.pt")
shutil.copy2(repo / "yolo11n.pt", "yolo11n.pt")
```

Run frame analysis:

```python
import sys
sys.path.insert(0, "src")

from pulsegraph.vision.road_observer import PulseRoadObserver

observer = PulseRoadObserver()  # CPU by default
result = observer.analyze_frame("road-image.jpg", conf_thresh=0.45)

print(result["counts"])
for detection in result["detections"]:
    print(detection["class"], detection["bbox"], detection["confidence"])
```

The result also includes `annotated_rgb`, `pothole_max_confidence`, `surface_model_available`, `review_required`, and `route_change_allowed`. The traffic checkpoint is needed even when only reviewing pothole detections because `PulseRoadObserver` loads both models during initialization. Inference defaults to CPU. Set `PULSEGRAPH_VISION_DEVICE=0` only when CUDA use is intentional.

To associate an observation with the graph, use `PulseRoadObserver.match_observation_to_edge(...)` with the Abidjan graph and supplied latitude, longitude, and optional heading. It measures distance to road geometry, including points between graph nodes. It does not infer GPS from the image.

## Integrate the route component in another Python app

From a checkout of this repository, install only the extras the host app needs:

```bash
python -m pip install -e '.[vision,api]'
```

The graph is supplied by the host app and is not bundled in the Python package. The router accepts optional speed multipliers or an injected speed predictor with `departure_hour` and `weather` keyword arguments, so an integrator can connect its own calibrated traffic model:

```python
from datetime import datetime, timezone
from pulsegraph.routing import PulseGraphRouter, RoadObservation

# road_graph is a directed networkx.MultiDiGraph loaded by the host app.
# projected_lat/lon must locate the detected road event, not just the camera.
observation = RoadObservation.from_detection(
    {"class": "pothole", "confidence": 0.87, "bbox": [180, 250, 270, 315]},
    observation_id="camera-42-frame-108-box-1",
    captured_at=datetime.now(timezone.utc),
    projected_lat=5.3380,
    projected_lon=-4.0110,
    heading_deg=90.0,
)
router = PulseGraphRouter(road_graph, speed_predictor=my_edge_speed_predictor)
result = router.plan_routes(
    origin=(5.3265, -4.0205),
    destination=(5.3496, -3.9786),
    observations=[observation],
    departure_hour=17,
    weather="clear",
    vehicle_type="car",
)
```

`result["routes"]` contains distinct route candidates. `result["observation_fusion"]` reports which detections matched the graph, which were ignored and why, and which directed edges received soft penalties or confirmed closures. A public PyPI release and a locally trained Abidjan edge-delay model are not available yet; this interface is currently distributed from the source checkout.

By default, observation weight decays with a 15-minute half-life and expires after 60 minutes. One unconfirmed pothole candidate contributes at most about a 2% edge-time increase; it cannot close an edge. A confirmed closure can block its matched directed edge. These are conservative integration rules, not learned severity estimates, and can be configured on `PulseGraphRouter`.

## Run the API

Install the complete dependencies and expose `src` on `PYTHONPATH`:

```bash
python -m pip install -r requirements-full.txt
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 10 python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the generated OpenAPI interface. The API loads and indexes the road graph when its module starts. Its hazard store is a local JSON file. The current API has permissive CORS and no authentication; secure those components and persistence before exposing it to public traffic.

## Train the models

### Road-surface detector

The training script downloads `Ryukijano/Pothole-detection-Yolov8`, remaps its labels to `pothole_damage`, starts from `yolo11s.pt`, trains at 640-pixel input size, and writes the best checkpoint to `models/vision/road_surface_v2.pt`:

```bash
python -m pip install -r requirements-full.txt
python scripts/train_vision_v2.py
```

Training can use CUDA if PyTorch detects a GPU and consumes substantially more power and memory than inference. Keep the machine connected to power and adjust `batch` for available GPU memory before running on a constrained device. The command trains the vision model; it is separate from starting Streamlit.

### Traffic-speed model

Train the STGCN and refresh `models/training_metrics.json` with:

```bash
python -m pip install -r requirements-full.txt
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 10 python -m pulsegraph.models.train
```

The checked-in metrics report test-set MAE of about 1.25 km/h, but those values are for METR-LA and must not be interpreted as Abidjan performance. Start FastAPI with `TOMTOM_API_KEY` set and collect local samples before using the Abidjan training entry point, which requires a CUDA-visible Quadro T500:

```bash
.venv/bin/python scripts/collect_abidjan_traffic.py --interval-minutes 15
python scripts/train_abidjan_traffic.py --epochs 50 --batch-size 8 --max-temp-c 78
```

The training script stops if AC power, CUDA/T500, at least 14 days of complete 15-minute probe bins, or an adequate temperature margin is missing. It compares test MAE with persistence and writes a separate Abidjan checkpoint and report under `models/abidjan_traffic/`. See [the Abidjan data pipeline](docs/abidjan_traffic_data.md) for source and coverage limits.

## API reference

| Method and path | Purpose |
| --- | --- |
| `GET /api/health` | Graph counts and in-memory telemetry counts |
| `GET /api/landmarks` | Landmark, vehicle, weather, and hazard configuration |
| `GET /api/places/search?q=...` | Search the curated Abidjan place directory |
| `POST /api/route` | Calculate a route, optional multi-stop trip, and turn instructions |
| `POST /api/route/vision-aware` | Rank route options using timestamped, geolocated road observations |
| `POST /api/navigation/step` | Evaluate a navigation step and reroute when appropriate |
| `POST /api/drive/tick` | Process a driver GPS/speed/heading tick |
| `POST /api/report-hazard` | Add a reported hazard to the local hazard store |
| `DELETE /api/hazards` | Clear local hazards and in-memory telemetry |
| `GET /api/weather/live` | Request the configured weather helper |
| `POST /api/telemetry/sync-external` | Attempt external corridor traffic synchronization |
| `POST /api/telemetry/simulate-rush` | Inject a synthetic congestion scenario for development |

For exact request schemas, use `/docs`. External live data depends on working provider configuration and network access; the presence of an endpoint alone does not guarantee fresh observations.

## Repository map

```text
app.py                         Streamlit map and route planner UI
app/api/main.py                FastAPI application
src/pulsegraph/routing/        Graph routing, search, hazards, and navigation
src/pulsegraph/models/         PulseSTGCN model and training code
src/pulsegraph/vision/         PulseRoadObserver image-analysis pipeline
src/pulsegraph/data/           Graph and traffic data loaders/fusion helpers
scripts/                       Dataset preparation and training entry points
data/interim/                  Routing graph used by the applications
data/raw/                      Source graph and traffic dataset files
data/processed/                Centrality, scaler, and generated reports
models/                        STGCN and vision checkpoints
docs/                          Training and deployment notes
tests/                         Routing, graph math, realtime, and API tests
```

## Validation and limitations

The current vision training record reports these validation results for its 100-image validation split:

| Metric | Value |
| --- | ---: |
| Precision | 0.512 |
| Recall | 0.465 |
| mAP50 | 0.453 |
| mAP50–95 | 0.213 |

These are the logged results from `runs/vision/pulsegraph_surface_v2/results.csv`, with the selected checkpoint at epoch 35. They are not a field benchmark and do not prove performance on Abidjan road conditions. Review detections before creating a hazard report.

Important limits:

- Road graph coverage and names depend on the checked-in OpenStreetMap-derived snapshot.
- The only measured traffic checkpoint is METR-LA and is not used for Abidjan. Current Abidjan route speed estimates remain heuristic until the local probe collector accumulates enough observations to train and validate a separate model.
- The vision detector has one custom road-surface class. The COCO detector is generic, and the water candidate uses a color heuristic.
- The Streamlit experience plans a route; it is not a continuously updated navigation system.
- Route estimates and hazard penalties are decision-support outputs, not guarantees of ETA, road safety, or vehicle behavior.
- No detection should directly control steering, braking, or an automatic vehicle maneuver.

Run the test suite in a development environment with:

```bash
python -m pip install -r requirements-dev.txt
pytest -q
```

## Deployment

The Streamlit Community Cloud entry point is `app.py`; `requirements.txt` is the app-only runtime manifest. The current app needs the graph and traffic data assets from this repository. Deployment instructions and the separate Hugging Face model details are in [`docs/deployment.md`](docs/deployment.md).

The vision weights are hosted separately on Hugging Face. The Streamlit navigation page does not download or run them. Hugging Face's Streamlit-specific Spaces SDK is deprecated; use Streamlit Community Cloud for the GitHub-connected app or Docker if creating an HF Space.

## Licensing and data attribution

The Hugging Face model repository declares AGPL-3.0 for the YOLO-based weights and observer distribution, subject to any applicable Ultralytics Enterprise agreement. The public GitHub source repository does not yet contain a root `LICENSE` file; the model card is not a substitute for licensing the complete source tree. The dataset export's `README.dataset.txt` attributes its images to the Roboflow Universe project `project-ssayl/potholes-detection-d4rma` under CC BY 4.0; retain that attribution. The Hugging Face dataset repository also declares `openrail` metadata, so preserve both source records when redistributing the trained model. See the [vision model card](https://huggingface.co/Ephrem-dev01/pulsegraph-road-surface-v2) and [`docs/vision_training.md`](docs/vision_training.md).
