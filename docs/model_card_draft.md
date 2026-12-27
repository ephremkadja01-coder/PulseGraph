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

# PulseGraph Road Observer

PulseGraph Road Observer is the image-analysis component of PulseGraph. It combines a fine-tuned road-surface detector, a general traffic-object detector, and a separate visual water-candidate heuristic. It returns bounding boxes, class counts, confidence values where available, and an annotated image for review.

## What is in this repository

- `road_surface_v2.pt`: YOLO11s fine-tuned to detect the `pothole_damage` class.
- `yolo11n.pt`: the general COCO detector used by `PulseRoadObserver` for people, bicycles, cars, motorcycles, buses, and trucks. These are generic COCO classes, not locally trained Abidjan classes.

The source implementation is [`PulseRoadObserver`](https://github.com/ephremkadja01-coder/PulseGraph/blob/main/src/pulsegraph/vision/road_observer.py). It also produces `water_candidate` boxes from a color heuristic. That signal is not a learned flood detector and is not a confirmed flood report.

## How PulseGraph uses the outputs

The observer reports visual evidence for downstream review. A pothole candidate or water candidate does not automatically change a route. PulseGraph's road graph, traffic forecast, and route planner are separate components in the source repository; they are not encoded in `road_surface_v2.pt`.

The outputs can support a broader road-awareness workflow: inspect a frame, review road damage and nearby traffic objects, then associate a confirmed observation with a location through the application. A still image alone does not provide reliable physical distance, GPS position, object motion, or lane assignment.

## Training and evaluation

The road-surface detector was fine-tuned from YOLO11s for 40 epochs at 640-pixel image size on 200 training images and evaluated on 100 validation images. Its only trained class is `pothole_damage`. The best validation checkpoint was saved at epoch 35.

| Validation metric | Result |
| --- | ---: |
| Precision | 0.512 |
| Recall | 0.465 |
| mAP50 | 0.453 |
| mAP50–95 | 0.213 |

These figures describe this validation split. They are not an independent field benchmark for Abidjan. The training data is the `Ryukijano/Pothole-detection-Yolov8` export, attributed in its source files to the Roboflow Universe potholes project under CC BY 4.0. The training and evaluation details are in [`docs/vision_training.md`](https://github.com/ephremkadja01-coder/PulseGraph/blob/main/docs/vision_training.md).

## Inference

Use the source repository's implementation and place both checkpoint files where its constants expect them (`models/vision/road_surface_v2.pt` and `yolo11n.pt`):

```python
from pulsegraph.vision.road_observer import PulseRoadObserver

observer = PulseRoadObserver()
result = observer.analyze_frame("road-image.jpg")
print(result["counts"])
print(result["detections"])
```

Inference uses CPU by default. Set `PULSEGRAPH_VISION_DEVICE=0` only when intentionally using CUDA.

## Safety and limitations

- Detections are candidates and require visual or operational confirmation.
- The custom checkpoint detects pothole damage; it does not classify severity, estimate depth, measure distance, or identify a safe maneuver.
- Traffic detections come from a generic COCO model and do not establish right-of-way, trajectory, or collision risk.
- The water output is a color heuristic, not flood classification.
- Do not use these outputs as an autonomous steering or braking command.

## Licensing and attribution

The dataset export identifies its source as the Roboflow Universe project `project-ssayl/potholes-detection-d4rma` and states CC BY 4.0. Attribute that source when redistributing the fine-tuned detector. The Ultralytics YOLO implementation and models are distributed under AGPL-3.0 unless a separate Enterprise License applies. The source project and weights must be distributed consistently with the applicable terms. See the [Ultralytics license](https://www.ultralytics.com/license) and the source dataset attribution in its [README.dataset.txt](https://huggingface.co/datasets/Ryukijano/Pothole-detection-Yolov8/blob/main/README.dataset.txt).
