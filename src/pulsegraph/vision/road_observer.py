import os
import time
from pathlib import Path

import cv2
import numpy as np
import networkx as nx
from ultralytics import YOLO

SURFACE_WEIGHTS = Path("models/vision/road_surface_v2.pt")
FALLBACK_WEIGHTS = Path("models/vision/best.pt")
TRAFFIC_WEIGHTS = Path("yolo11n.pt")
INFERENCE_DEVICE = os.getenv("PULSEGRAPH_VISION_DEVICE", "cpu")

COCO_TO_ABIDJAN = {
    2: "car",          # voiture
    5: "bus_gbaka",    # bus / gbaka
    7: "bus_gbaka",    # camion / minicar
    3: "moto",         # moto
    1: "moto",         # deux-roues
    0: "obstacle",     # pieton sur chaussee
    11: "obstacle",    # panneau / blocage
}

class PulseRoadObserver:
    """
    Detecteur hybride 6 classes pour PulseGraph Abidjan :
    1. flooded_road (analyse colorimetrique + reflets eau sur chaussee)
    2. pothole (modele YOLO fine-tune surface)
    3. car, 4. bus_gbaka, 5. moto, 6. obstacle (detecteur trafic YOLO11n)
    """
    def __init__(self):
        w_path = SURFACE_WEIGHTS if SURFACE_WEIGHTS.exists() else (FALLBACK_WEIGHTS if FALLBACK_WEIGHTS.exists() else None)
        if not TRAFFIC_WEIGHTS.is_file():
            raise FileNotFoundError(f"Poids du détecteur de trafic introuvables : {TRAFFIC_WEIGHTS}")
        self.inference_device = INFERENCE_DEVICE
        self.surface_model = YOLO(str(w_path)) if w_path else None
        self.traffic_model = YOLO(str(TRAFFIC_WEIGHTS))

    def _detect_water_flooding(self, bgr_img: np.ndarray) -> list[dict]:
        """Detecte les larges nappes d'eau boueuse ou reflets lagunaires sur la moitie basse (chaussee)."""
        h, w, _ = bgr_img.shape
        road_roi = bgr_img[int(h * 0.45):, :]
        hsv = cv2.cvtColor(road_roi, cv2.COLOR_BGR2HSV)
        # Teintes eau boueuse / gris-bleu reflechissant a faible saturation et brillance moderee
        mask_muddy = cv2.inRange(hsv, np.array([8, 25, 45]), np.array([32, 165, 195]))
        mask_glare = cv2.inRange(hsv, np.array([85, 10, 110]), np.array([135, 95, 235]))
        water_mask = cv2.bitwise_or(mask_muddy, mask_glare)

        contours, _ = cv2.findContours(water_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        flood_boxes = []
        roi_area = float(road_roi.shape[0] * road_roi.shape[1])
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area > roi_area * 0.14:
                x, y, bw, bh = cv2.boundingRect(cnt)
                conf = min(0.94, round(0.62 + (area / roi_area), 2))
                flood_boxes.append({
                    "class": "flooded_road",
                    "confidence": conf,
                    "bbox": [int(x), int(y + h * 0.45), int(x + bw), int(y + h * 0.45 + bh)],
                })
        return flood_boxes

    def analyze_frame(self, image_path_or_array, conf_thresh: float = 0.30) -> dict:
        if isinstance(image_path_or_array, (str, Path)):
            img = cv2.imread(str(image_path_or_array))
        else:
            img = image_path_or_array.copy()
        if img is None or img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Image invalide : une image couleur BGR lisible est requise.")

        detections = []
        counts = {"flooded_road": 0, "pothole": 0, "car": 0, "bus_gbaka": 0, "moto": 0, "obstacle": 0}

        # 1. Detection nids-de-poule / chaussee degradee
        if self.surface_model is not None:
            res_surf = self.surface_model.predict(
                img, conf=conf_thresh, device=self.inference_device, verbose=False
            )[0]
            for box in res_surf.boxes:
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                c = round(float(box.conf[0]), 2)
                detections.append({"class": "pothole", "confidence": c, "bbox": [x1, y1, x2, y2]})
                counts["pothole"] += 1

        # 2. Detection trafic & obstacles (car, bus_gbaka, moto, obstacle)
        res_traf = self.traffic_model.predict(
            img, conf=conf_thresh, device=self.inference_device, verbose=False
        )[0]
        for box in res_traf.boxes:
            cls_id = int(box.cls[0])
            if cls_id in COCO_TO_ABIDJAN:
                label = COCO_TO_ABIDJAN[cls_id]
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                c = round(float(box.conf[0]), 2)
                detections.append({"class": label, "confidence": c, "bbox": [x1, y1, x2, y2]})
                counts[label] += 1

        # 3. Detection chaussee inondee
        for fb in self._detect_water_flooding(img):
            detections.append(fb)
            counts["flooded_road"] += 1

        # Calcul du score de severite routiere et de la vitesse effective deduite
        vehicle_load = counts["car"] + 1.8 * counts["bus_gbaka"] + 0.4 * counts["moto"]
        road_hazard_score = min(1.0, round(0.45 * counts["flooded_road"] + 0.25 * counts["pothole"] + 0.20 * counts["obstacle"], 2))
        congestion_score = min(1.0, round(vehicle_load / 14.0, 2))

        inferred_speed_kmh = 45.0
        if counts["flooded_road"] > 0:
            inferred_speed_kmh = 7.0
        elif counts["pothole"] >= 2 or congestion_score >= 0.70:
            inferred_speed_kmh = 10.0
        elif counts["pothole"] == 1 or congestion_score >= 0.45:
            inferred_speed_kmh = 18.0

        annotated = self._draw_boxes(img.copy(), detections)
        return {
            "detections": detections,
            "counts": counts,
            "road_hazard_score": road_hazard_score,
            "congestion_score": congestion_score,
            "inferred_speed_kmh": inferred_speed_kmh,
            "reroute_recommended": (counts["flooded_road"] > 0 or counts["pothole"] >= 2 or congestion_score >= 0.70),
            "annotated_rgb": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
        }

    def _draw_boxes(self, img: np.ndarray, detections: list[dict]) -> np.ndarray:
        palette = {
            "flooded_road": (255, 120, 0),
            "pothole": (0, 69, 255),
            "bus_gbaka": (0, 165, 255),
            "car": (235, 180, 0),
            "moto": (80, 220, 100),
            "obstacle": (50, 50, 255),
        }
        for d in detections:
            x1, y1, x2, y2 = d["bbox"]
            color = palette.get(d["class"], (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            txt = f"{d['class']} {int(d['confidence']*100)}%"
            cv2.putText(img, txt, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
        return img

    def inject_visual_observation_to_graph(
        self, G: nx.MultiDiGraph, lat: float, lon: float, analysis: dict, heading_deg: float | None = None
    ) -> tuple[int, int]:
        """Projette la detection camera sur l'arete GPS exacte (u, v) du graphe d'Abidjan."""
        from pulsegraph.routing.realtime_tracker import heading_aware_map_match, LIVE_TELEMETRY_STORE

        u, v = heading_aware_map_match(G, lat, lon, heading_deg=heading_deg)
        LIVE_TELEMETRY_STORE[(u, v)] = {
            "speed_kmh": float(analysis["inferred_speed_kmh"]),
            "ts": time.time(),
            "samples": 3,
            "source": "dashcam_vision",
        }
        return u, v
