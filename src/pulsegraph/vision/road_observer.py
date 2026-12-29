import os
from pathlib import Path

import cv2
import networkx as nx
import numpy as np
from ultralytics import YOLO

SURFACE_WEIGHTS = Path("models/vision/road_surface_v3.pt")
SURFACE_V2_WEIGHTS = Path("models/vision/road_surface_v2.pt")
FALLBACK_WEIGHTS = Path("models/vision/best.pt")
TRAFFIC_WEIGHTS = Path("yolo11n.pt")
INFERENCE_DEVICE = os.getenv("PULSEGRAPH_VISION_DEVICE", "cpu")

# COCO class IDs. A COCO detector cannot identify a gbaka specifically, and a
# stop sign is not a road blockage, so neither is reported as such here.
COCO_TO_ABIDJAN = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

CLASS_COLORS = {
    "pothole": (0, 69, 255),
    "manhole": (180, 120, 255),
    "water_candidate": (255, 120, 0),
    "person": (50, 50, 255),
    "bicycle": (80, 220, 100),
    "motorcycle": (80, 220, 100),
    "car": (235, 180, 0),
    "bus": (0, 165, 255),
    "truck": (180, 120, 255),
}


class PulseRoadObserver:
    """Analyse une image fixe sans transformer une détection en détour automatique."""

    def __init__(self) -> None:
        surface_path = next(
            (path for path in (SURFACE_WEIGHTS, SURFACE_V2_WEIGHTS, FALLBACK_WEIGHTS) if path.is_file()),
            None,
        )
        if not TRAFFIC_WEIGHTS.is_file():
            raise FileNotFoundError(f"Poids du détecteur de trafic introuvables : {TRAFFIC_WEIGHTS}")

        self.inference_device = INFERENCE_DEVICE
        self.surface_model = YOLO(str(surface_path)) if surface_path else None
        self.traffic_model = YOLO(str(TRAFFIC_WEIGHTS))

    def _detect_water_candidates(self, bgr_img: np.ndarray) -> list[dict]:
        """Signale une grande zone de couleur compatible avec l'eau; ce n'est pas une détection de crue."""
        height = bgr_img.shape[0]
        roi_top = int(height * 0.55)
        road_roi = bgr_img[roi_top:, :]
        hsv = cv2.cvtColor(road_roi, cv2.COLOR_BGR2HSV)
        muddy = cv2.inRange(hsv, np.array([8, 25, 45]), np.array([32, 165, 195]))
        glare = cv2.inRange(hsv, np.array([85, 10, 110]), np.array([135, 95, 235]))
        mask = cv2.bitwise_or(muddy, glare)
        kernel = np.ones((5, 5), dtype=np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_area = float(road_roi.shape[0] * road_roi.shape[1])
        candidates = []
        for contour in contours:
            area_ratio = cv2.contourArea(contour) / max(roi_area, 1.0)
            if area_ratio < 0.25:
                continue
            x, y, box_width, box_height = cv2.boundingRect(contour)
            candidates.append(
                {
                    "class": "water_candidate",
                    "confidence": None,
                    "area_ratio": round(area_ratio, 3),
                    "bbox": [x, y + roi_top, x + box_width, y + roi_top + box_height],
                    "evidence": "heuristique couleur, confirmation requise",
                }
            )
        return candidates

    def analyze_frame(self, image_path_or_array, conf_thresh: float = 0.45) -> dict:
        if isinstance(image_path_or_array, (str, Path)):
            image = cv2.imread(str(image_path_or_array))
        elif image_path_or_array is None:
            image = None
        else:
            image = np.asarray(image_path_or_array)

        if image is None or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image invalide : une image couleur BGR lisible est requise.")
        if not 0.0 < conf_thresh < 1.0:
            raise ValueError("Le seuil de confiance doit être compris entre 0 et 1.")

        detections: list[dict] = []
        counts = {
            "pothole": 0,
            "manhole": 0,
            "water_candidate": 0,
            "person": 0,
            "bicycle": 0,
            "motorcycle": 0,
            "car": 0,
            "bus": 0,
            "truck": 0,
        }

        if self.surface_model is not None:
            result = self.surface_model.predict(
                image,
                conf=conf_thresh,
                device=self.inference_device,
                verbose=False,
            )[0]
            for box in result.boxes:
                class_id = int(box.cls[0])
                names = self.surface_model.names
                if isinstance(names, dict):
                    model_class = str(names.get(class_id, "")).casefold()
                else:
                    model_class = str(names[class_id]).casefold() if class_id < len(names) else ""
                if model_class in {"manhole", "manhole_cover"}:
                    surface_class = "manhole"
                elif model_class in {"pothole", "pothole_damage", "road_anomaly", ""}:
                    # Older PulseGraph checkpoints only have one generic pothole class.
                    surface_class = "pothole"
                else:
                    continue
                x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
                confidence = float(box.conf[0])
                detections.append(
                    {
                        "class": surface_class,
                        "confidence": round(confidence, 3),
                        "bbox": [x1, y1, x2, y2],
                        "evidence": "modèle de surface; vérification visuelle requise",
                    }
                )
                counts[surface_class] += 1

        traffic_result = self.traffic_model.predict(
            image,
            conf=max(conf_thresh, 0.40),
            device=self.inference_device,
            verbose=False,
        )[0]
        for box in traffic_result.boxes:
            class_id = int(box.cls[0])
            label = COCO_TO_ABIDJAN.get(class_id)
            if label is None:
                continue
            x1, y1, x2, y2 = (int(value) for value in box.xyxy[0].tolist())
            detections.append(
                {
                    "class": label,
                    "confidence": round(float(box.conf[0]), 3),
                    "bbox": [x1, y1, x2, y2],
                    "evidence": "détecteur COCO générique",
                }
            )
            counts[label] += 1

        water_candidates = self._detect_water_candidates(image)
        detections.extend(water_candidates)
        counts["water_candidate"] = len(water_candidates)

        pothole_confidences = [
            detection["confidence"]
            for detection in detections
            if detection["class"] == "pothole"
        ]
        annotated = self._draw_boxes(image.copy(), detections)
        return {
            "detections": detections,
            "counts": counts,
            "pothole_max_confidence": max(pothole_confidences, default=0.0),
            "surface_model_available": self.surface_model is not None,
            "route_change_allowed": False,
            "review_required": bool(pothole_confidences or water_candidates),
            "annotated_rgb": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
        }

    def _draw_boxes(self, image: np.ndarray, detections: list[dict]) -> np.ndarray:
        display_names = {
            "pothole": "trou candidat",
            "manhole": "plaque d’égout",
            "water_candidate": "couleur eau ?",
            "person": "personne",
            "bicycle": "vélo",
            "motorcycle": "moto",
            "car": "voiture",
            "bus": "bus",
            "truck": "camion",
        }
        for detection in detections:
            x1, y1, x2, y2 = detection["bbox"]
            color = CLASS_COLORS.get(detection["class"], (255, 255, 255))
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            confidence = detection.get("confidence")
            suffix = f" {confidence:.0%}" if confidence is not None else " · heuristique"
            text = f"{display_names.get(detection['class'], detection['class'])}{suffix}"
            cv2.putText(
                image,
                text,
                (x1, max(18, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                color,
                2,
            )
        return image

    def match_observation_to_edge(
        self,
        graph: nx.MultiDiGraph,
        lat: float,
        lon: float,
        heading_deg: float | None = None,
    ) -> tuple[int, int]:
        """Projette une position fournie par l'utilisateur sur une arête; ne crée aucun impact de route."""
        from pulsegraph.routing.spatial_index import nearest_directed_edge_fast

        edge, distance_m = nearest_directed_edge_fast(graph, lat, lon, heading_deg=heading_deg)
        if distance_m > 100.0:
            raise ValueError(
                f"Le point choisi est à {distance_m:.0f} m d'une route du graphe. "
                "Choisissez un point plus proche d'une chaussée."
            )
        if not graph.has_edge(*edge):
            raise ValueError("Aucune arête routière exploitable à proximité du point choisi.")
        return edge
