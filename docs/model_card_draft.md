---
pipeline_tag: object-detection
tags:
  - yolov11
  - pothole-detection
  - computer-vision
  - abidjan
---

# PulseGraph Road Surface v2

This private model repository contains the PulseGraph YOLO11s checkpoint for detecting candidate potholes in road images.

## Intended use

- Architecture: YOLO11s, fine-tuned for one object class.
- Class: `pothole_damage`.
- Checkpoint: `road_surface_v2.pt`.
- Inference entry point in the source project: `pulsegraph.vision.road_observer.PulseRoadObserver`.

The output is a visual candidate for human review. It does not estimate physical distance or severity and must not trigger an automatic steering or route-change decision.

## Training data and evaluation

The training run used the Hugging Face dataset `Ryukijano/Pothole-detection-Yolov8` and is documented in the source project's `docs/vision_training.md`. The reported validation metrics were precision 0.512, recall 0.465, mAP50 0.453, and mAP50–95 0.213. The validation set is small and these figures do not establish performance on Abidjan roads.

The source dataset card declares `openrail`, but its README is empty. The redistribution terms for the source data and resulting checkpoint still need confirmation. This repository is private while that review is pending. No public redistribution license is asserted here.

## Limitations

The model was trained on a small external dataset. Lighting, camera position, weather, road materials, and local appearance can affect detections. It is not validated as a safety system.

## Inference

In the PulseGraph source checkout, install `requirements-full.txt` and run:

```python
from pulsegraph.vision.road_observer import PulseRoadObserver

observer = PulseRoadObserver()
result = observer.analyze_frame("road-image.jpg")
```

Inference defaults to CPU. The surrounding source project currently looks for this checkpoint at `models/vision/road_surface_v2.pt`.
