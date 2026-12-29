"""Inference helpers for the separately trained Abidjan corridor model."""

import csv
import functools
import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from pulsegraph.config import ABIDJAN_TRAFFIC_PROBES_PATH, MODELS_DIR
from pulsegraph.models.stgcn import PulseSTGCN

MODEL_DIR = MODELS_DIR / "abidjan_traffic"
WEIGHTS_PATH = MODEL_DIR / "pulse_abidjan_stgcn.pt"
METADATA_PATH = MODEL_DIR / "metadata.json"
SEQ_LEN = 8
HORIZON = 4


@functools.lru_cache(maxsize=2)
def _load_model(weights_mtime_ns: int, metadata_mtime_ns: int):
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    coords = np.asarray(metadata["corridor_coordinates"], dtype=np.float32)
    count = len(coords)
    xy = np.column_stack((
        coords[:, 0] * 110574.0,
        coords[:, 1] * 111320.0 * math.cos(math.radians(5.35)),
    ))
    distance = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    adjacency = np.eye(count, dtype=np.float32)
    for node in range(count):
        neighbors = np.argsort(distance[node])[1:4]
        adjacency[node, neighbors] = 1.0
        adjacency[neighbors, node] = 1.0
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.diag(np.power(degree, -0.5))
    adjacency_tensor = torch.tensor(inv_sqrt @ adjacency @ inv_sqrt, dtype=torch.float32)
    model = PulseSTGCN(in_features=8, hidden_channels=16, seq_len=SEQ_LEN, horizon=HORIZON)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model, adjacency_tensor, metadata


def _latest_complete_window(metadata: dict) -> tuple[np.ndarray, np.ndarray, float] | None:
    corridor_names = metadata["corridors"]
    grouped = defaultdict(lambda: defaultdict(list))
    with ABIDJAN_TRAFFIC_PROBES_PATH.open("r", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            try:
                stamp = datetime.fromisoformat(row["observed_at_utc"].replace("Z", "+00:00")).astimezone(timezone.utc)
                bucket = stamp.replace(minute=(stamp.minute // 15) * 15, second=0, microsecond=0)
                speed = float(row["current_speed_kmh"])
                free_flow = float(row["free_flow_speed_kmh"])
                raw_rain = row.get("rain_mm", "")
                rain = float(raw_rain) if raw_rain not in (None, "", "None") else float("nan")
                if row["corridor"] in corridor_names and 0 < speed <= 150 and free_flow > 0:
                    grouped[bucket][row["corridor"]].append((speed, free_flow, rain))
            except (KeyError, TypeError, ValueError):
                continue

    complete = []
    for stamp in sorted(grouped):
        samples = grouped[stamp]
        if all(name in samples for name in corridor_names):
            complete.append((stamp, samples))
    if len(complete) < SEQ_LEN:
        return None
    window = complete[-SEQ_LEN:]
    if any((b[0] - a[0]).total_seconds() != 900 for a, b in zip(window, window[1:])):
        return None
    if (datetime.now(timezone.utc) - window[-1][0]).total_seconds() > 1800:
        return None

    mean = float(metadata["speed_mean_kmh"])
    std = max(float(metadata["speed_std_kmh"]), 1e-3)
    features, free_flow_window = [], []
    for stamp, samples in window:
        values = [samples[name] for name in corridor_names]
        speeds = np.asarray([np.median([row[0] for row in records]) for records in values], dtype=np.float32)
        free_flow = np.asarray([np.median([row[1] for row in records]) for records in values], dtype=np.float32)
        rains = [row[2] for records in values for row in records if math.isfinite(row[2])]
        rain = float(np.median(rains)) if rains else float("nan")
        hour = stamp.hour + stamp.minute / 60.0
        weekday = stamp.weekday()
        rainfall = min(rain, 20.0) / 20.0 if math.isfinite(rain) else 0.0
        vector = np.stack((
            (speeds - mean) / std,
            speeds / np.maximum(free_flow, 1.0),
            np.full(len(speeds), rainfall, dtype=np.float32),
            np.full(len(speeds), float(math.isfinite(rain)), dtype=np.float32),
            np.full(len(speeds), math.sin(2 * math.pi * hour / 24), dtype=np.float32),
            np.full(len(speeds), math.cos(2 * math.pi * hour / 24), dtype=np.float32),
            np.full(len(speeds), math.sin(2 * math.pi * weekday / 7), dtype=np.float32),
            np.full(len(speeds), math.cos(2 * math.pi * weekday / 7), dtype=np.float32),
        ), axis=-1)
        features.append(vector)
        free_flow_window.append(free_flow)
    last_rains = [row[2] for records in window[-1][1].values() for row in records if math.isfinite(row[2])]
    latest_rain = float(np.median(last_rains)) if last_rains else float("nan")
    return np.asarray(features, dtype=np.float32), np.asarray(free_flow_window[-1], dtype=np.float32), latest_rain


def predict_abidjan_speed_multipliers(departure_hour: int, weather: str = "clear") -> dict[int, float] | None:
    """Forecast four 15-minute average speed ratios, or return None if stale."""
    if not WEIGHTS_PATH.is_file() or not METADATA_PATH.is_file() or not ABIDJAN_TRAFFIC_PROBES_PATH.is_file():
        return None
    now = datetime.now(timezone.utc)
    # The model's one-hour horizon is only valid for a departure in the current hour.
    if departure_hour % 24 != now.hour:
        return None
    data = _latest_complete_window(json.loads(METADATA_PATH.read_text(encoding="utf-8")))
    if data is None:
        return None
    features, free_flow, latest_rain = data
    model, adjacency, metadata = _load_model(WEIGHTS_PATH.stat().st_mtime_ns, METADATA_PATH.stat().st_mtime_ns)
    x = torch.tensor(features, dtype=torch.float32).unsqueeze(0)
    with torch.inference_mode():
        normalized = model(x, adjacency).squeeze(0).numpy()
    speeds = normalized * float(metadata["speed_std_kmh"]) + float(metadata["speed_mean_kmh"])
    ratios = np.mean(np.clip(speeds, 2.0, 130.0) / np.maximum(free_flow, 1.0), axis=1)
    weather_factors = {"clear": 1.0, "light_rain": 0.86, "heavy_rain": 0.68}
    observed_weather = (
        "unknown" if not math.isfinite(latest_rain)
        else "heavy_rain" if latest_rain >= 4.0
        else "light_rain" if latest_rain >= 0.3
        else "clear"
    )
    if observed_weather != "unknown":
        ratios *= weather_factors.get(weather, 1.0) / weather_factors[observed_weather]
    return {slot: round(float(np.clip(ratio, 0.20, 1.05)), 3) for slot, ratio in enumerate(ratios)}
