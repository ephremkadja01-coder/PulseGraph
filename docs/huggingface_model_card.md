---
pipeline_tag: object-detection
license: agpl-3.0
tags:
  - yolov11
  - road-safety
  - pothole-detection
  - traffic-scene
  - abidjan
---

# PulseGraph Road Observer — Vision Components

[![Object detection](https://img.shields.io/badge/Task-Object%20Detection-5B5BD6)](https://huggingface.co/tasks/object-detection)
[![YOLO11](https://img.shields.io/badge/Architecture-YOLO11-111827)](https://www.ultralytics.com/)
[![License](https://img.shields.io/badge/License-AGPL--3.0-blue)](https://www.gnu.org/licenses/agpl-3.0.html)
[![Source code](https://img.shields.io/badge/Source-PulseGraph-181717?logo=github)](https://github.com/ephremkadja01-coder/PulseGraph)

PulseGraph's main product goal is a reusable route-optimization component that combines road graphs and computer-vision observations to help applications avoid delays and road hazards. This Hugging Face repository supplies the vision checkpoints used by that system; it is not itself the route optimizer or a separately trained end-to-end graph-and-vision checkpoint.

The observer combines a custom road-damage detector, a general traffic-object detector, and an image heuristic for possible water-like regions. It returns evidence for review: boxes, labels, confidence where the model provides it, counts, and an annotated image.

The routing graph, traffic-speed model, Streamlit map, and FastAPI service live in the linked PulseGraph source repository; they are not functions encoded in either vision checkpoint. The Streamlit map does not load these vision weights. The source repository now has an in-tree `PulseGraphRouter.plan_routes(...)` façade and a `POST /api/route/vision-aware` endpoint: a host app can provide time-stamped, geolocated detections, which are map-matched and applied as bounded, age-weighted route-edge penalties. This is graph search with a learned image detector and explicit fusion rules; it is not yet a locally trained Abidjan edge-delay model. The observer cannot infer GPS or physical distance from an unlocated still image.

## Model files

| File | Role | Classes or output |
| --- | --- | --- |
| `road_surface_v2.pt` | Fine-tuned YOLO11s road-surface detector | One custom class: `pothole_damage` |
| `yolo11n.pt` | Generic YOLO11n COCO detector used by the observer | Person, bicycle, car, motorcycle, bus, and truck |

The COCO detector is not fine-tuned for Abidjan. Its detections identify generic object classes; they do not estimate right-of-way, trajectory, distance, or collision risk.

## What happens to an image

`PulseRoadObserver.analyze_frame(...)` runs the image through both checkpoints and adds a separate water-candidate heuristic:

1. **Road damage:** the fine-tuned YOLO11s returns bounding boxes and confidence values for `pothole_damage`.
2. **Traffic objects:** YOLO11n returns bounding boxes and confidence values for supported COCO classes: `person`, `bicycle`, `car`, `motorcycle`, `bus`, and `truck`.
3. **Possible water-like region:** an OpenCV HSV color mask checks the lower part of the frame. A candidate must occupy at least 25% of that region. It has no learned confidence and can be caused by colors or reflections unrelated to water.
4. **Review output:** the observer returns detections, per-class counts, the maximum pothole confidence, review flags, and an annotated RGB image.

The image module sets `route_change_allowed` to `False`. A candidate detection does not automatically create a hazard or alter a route. The separate source method `match_observation_to_edge(...)` can associate coordinates supplied by an external GPS source to a graph edge; it does not derive coordinates from pixels.

## Quick start

Install the source project's complete vision dependencies:

```bash
python -m pip install -r requirements-full.txt
```

Download both weights and put them at the default paths used by the observer:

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

Run inference on an image file:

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

`analyze_frame` also accepts a color NumPy image in BGR channel order. The result is a dictionary with:

| Key | Meaning |
| --- | --- |
| `detections` | List of boxes, labels, confidence values, and evidence strings |
| `counts` | Count for each pothole, traffic, and water-candidate class |
| `pothole_max_confidence` | Highest custom pothole confidence, or `0.0` when none is found |
| `surface_model_available` | Whether a road-surface checkpoint was loaded |
| `review_required` | True when a pothole or water candidate needs review |
| `route_change_allowed` | Always false for this image-analysis result |
| `annotated_rgb` | Annotated image converted to RGB for display |

Inference runs on CPU by default. To opt into CUDA, set `PULSEGRAPH_VISION_DEVICE=0` in an environment that has a compatible CUDA PyTorch installation. The checkpoints are loaded when `PulseRoadObserver` is initialized, so reuse the observer across frames instead of constructing it for every image.

## Pass geolocated observations to graph routing

The caller must attach GPS and capture time from the camera or device. The image detector does not estimate them. `RoadObservation.from_detection(...)` can adapt a detector box, but its `projected_lat` and `projected_lon` arguments must locate the detected road event using camera calibration, depth, or another location source; the camera's own GPS is not automatically the hazard location. The current in-tree route façade applies soft, decaying costs to matching directed edges and permits a confirmed `blocked` or `road_blocked` observation to close an edge. An unconfirmed pothole is only a bounded, low-weight penalty.

```python
from datetime import datetime, timezone
import sys
sys.path.insert(0, "src")

import osmnx as ox
from pulsegraph.routing.vision_route_optimizer import PulseGraphRouter

graph = ox.load_graphml("data/interim/abidjan_strongly_connected.graphml")
router = PulseGraphRouter(graph)
result = router.plan_routes(
    origin={"lat": 5.3265, "lon": -4.0205},
    destination={"lat": 5.3496, "lon": -3.9786},
    departure_hour=17,
    observations=[{
        "observation_id": "camera-42-frame-108",
        "captured_at": datetime.now(timezone.utc),
        "lat": 5.3380,
        "lon": -4.0110,
        "heading_deg": 90.0,
        "class_name": "pothole_damage",
        "confidence": 0.87,
        "confirmed": False,
    }],
)
print(result["routes"])
print(result["observation_fusion"])
```

For service integration, the source API exposes `POST /api/route/vision-aware`. Its request accepts `origin`, `destination`, and an `observations` array with `observation_id`, ISO-8601 `captured_at`, `lat`, `lon`, `class_name`, optional `confidence` and `heading_deg`, and a `confirmed` flag. See the source repository's generated `/docs` endpoint for the full schema.

This façade uses the repository's current speed-multiplier provider by default. It accepts caller-provided multipliers or an injected predictor, but the checked-in STGCN uses METR-LA data and is not calibrated to Abidjan edge travel times. The in-tree façade is not yet published as a separately versioned pip package.

## Training details

The road-surface checkpoint was initialized from YOLO11s and fine-tuned for 40 epochs at `imgsz=640`. The training script remapped the source labels to one class, `pothole_damage`, and used mosaic, mixup, HSV value augmentation, and patience-based early stopping. The selected checkpoint is from epoch 35.

| Split | Images | Role |
| --- | ---: | --- |
| Train | 200 | Fine-tuning |
| Validation | 100 | Checkpoint evaluation |

The dataset used by the training script is [`Ryukijano/Pothole-detection-Yolov8`](https://huggingface.co/datasets/Ryukijano/Pothole-detection-Yolov8). The exported source files attribute the data to the Roboflow Universe project `project-ssayl/potholes-detection-d4rma` and state CC BY 4.0. The Hugging Face dataset repository also has `openrail` metadata. See the source export's [`README.dataset.txt`](https://huggingface.co/datasets/Ryukijano/Pothole-detection-Yolov8/blob/main/README.dataset.txt) and [`data.yaml`](https://huggingface.co/datasets/Ryukijano/Pothole-detection-Yolov8/blob/main/data.yaml). Keep the Roboflow attribution when redistributing the fine-tuned weights.

## Validation metrics

These values are from the training run's 100-image validation split (`runs/vision/pulsegraph_surface_v2/results.csv`). The best checkpoint was saved at epoch 35.

| Metric | Value |
| --- | ---: |
| Precision | 0.512 |
| Recall | 0.465 |
| mAP50 | 0.453 |
| mAP50–95 | 0.213 |

These are validation results for this split, not an independent field benchmark. They do not measure performance on roads, lighting, cameras, or weather conditions across Abidjan. No inference-latency benchmark is published here. The traffic detector retains generic COCO behavior and the water-candidate heuristic has no classification score.

## Intended use

The observer can help review road images for candidate pothole damage and common traffic objects. It is intended to become one input to a wider route-awareness workflow after an observation has been timestamped, located, matched to a directed road segment, and validated. A human or separately validated process must confirm detections before recording a hazard. The image output alone does not issue a route change.

For developers embedding PulseGraph, this repository provides the vision checkpoints and the source project provides the observer, route façade, and API endpoint. The route façade currently lives inside the source tree; a versioned standalone package and a calibrated Abidjan edge-delay model remain project milestones.

## Limitations and safety

- The custom road-surface checkpoint has one class and does not classify pothole severity or depth.
- A bounding box in a still image is not a physical distance estimate or GPS location.
- The COCO detector is not an Abidjan-specific traffic model and does not infer motion or right-of-way.
- The water signal is a thresholded color heuristic, not a trained flood detector.
- Lighting, blur, camera angle, occlusion, road materials, and weather can affect detections.
- The output must not control steering, braking, or an automatic driving maneuver.

## Source project

- [PulseGraph source repository](https://github.com/ephremkadja01-coder/PulseGraph)
- [Observer implementation](https://github.com/ephremkadja01-coder/PulseGraph/blob/main/src/pulsegraph/vision/road_observer.py)
- [Training record and metrics](https://github.com/ephremkadja01-coder/PulseGraph/blob/main/docs/vision_training.md)
- [Deployment and component notes](https://github.com/ephremkadja01-coder/PulseGraph/blob/main/docs/deployment.md)

## Licensing

This model repository declares AGPL-3.0 for the YOLO-based model and observer distribution, unless a separate Ultralytics Enterprise License applies. Ultralytics describes AGPL-3.0 as requiring the corresponding project source to be made available under AGPL terms for covered uses. The linked GitHub source repository is public. Consult the [Ultralytics license](https://www.ultralytics.com/license) and the [GNU AGPL-3.0 text](https://www.gnu.org/licenses/agpl-3.0.html) for the complete terms. The training data attribution above is separate and must be retained.
