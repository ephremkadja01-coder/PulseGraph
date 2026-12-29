"""Train the local corridor speed forecaster from real Abidjan probe records.

The script refuses METR-LA, generated traffic and CPU fallback. It requires a
minimum amount of complete, timestamped local TomTom/GPS data and a powered,
cool NVIDIA GPU before using the Quadro T500.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pulsegraph.config import ABIDJAN_TRAFFIC_PROBES_PATH, MODELS_DIR  # noqa: E402
from pulsegraph.data.live_traffic_fusion import ABIDJAN_VITAL_CORRIDORS  # noqa: E402
from pulsegraph.models.stgcn import PulseSTGCN  # noqa: E402

SEQ_LEN = 8
HORIZON = 4
MODEL_DIR = MODELS_DIR / "abidjan_traffic"
WEIGHTS_PATH = MODEL_DIR / "pulse_abidjan_stgcn.pt"
METADATA_PATH = MODEL_DIR / "metadata.json"
METRICS_PATH = MODEL_DIR / "metrics.json"
FEATURE_COUNT = 8


def _assert_power_and_gpu(max_temp_c: int) -> torch.device:
    ac_online = False
    for supply in Path("/sys/class/power_supply").glob("*"):
        if (supply / "type").exists() and (supply / "type").read_text().strip() == "Mains":
            ac_online = (supply / "online").exists() and (supply / "online").read_text().strip() == "1"
            break
    if not ac_online:
        raise RuntimeError("Entraînement annulé : branche le PC au secteur avant d’utiliser le GPU.")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA/T500 indisponible dans cet environnement; aucun entraînement CPU ne sera lancé.")

    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,temperature.gpu", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=10,
    )
    gpu_name, temperature = query.stdout.strip().splitlines()[0].split(",", maxsplit=1)
    if "T500" not in gpu_name:
        raise RuntimeError(f"GPU détecté : {gpu_name!r}; la Quadro T500 attendue n’est pas active.")
    if int(temperature.strip()) >= max_temp_c:
        raise RuntimeError(f"Entraînement annulé : T500 à {temperature.strip()} °C (limite {max_temp_c} °C).")
    print(f"GPU={gpu_name.strip()} · {temperature.strip()} °C · secteur branché")
    return torch.device("cuda:0")


def _load_complete_bins(path: Path) -> tuple[list[datetime], np.ndarray, np.ndarray, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Données locales absentes : {path}. Configure TOMTOM_API_KEY et collecte les sondes Abidjan."
        )

    names = [corridor["name"] for corridor in ABIDJAN_VITAL_CORRIDORS]
    rows_by_bin: dict[datetime, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    with path.open("r", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            try:
                stamp = datetime.fromisoformat(row["observed_at_utc"].replace("Z", "+00:00"))
                stamp = stamp.astimezone(timezone.utc)
                bucket = stamp.replace(minute=(stamp.minute // 15) * 15, second=0, microsecond=0)
                speed = float(row["current_speed_kmh"])
                free_flow = float(row["free_flow_speed_kmh"])
                rain = float(row["rain_mm"]) if row.get("rain_mm") not in (None, "", "None") else float("nan")
                if row["corridor"] in names and 0.0 < speed <= 150.0 and free_flow > 0:
                    rows_by_bin[bucket][row["corridor"]].append({
                        "speed": speed, "free_flow": free_flow, "rain": rain,
                    })
            except (KeyError, TypeError, ValueError):
                continue

    stamps, speeds, free_flows, rainfall = [], [], [], []
    for stamp in sorted(rows_by_bin):
        corridor_rows = rows_by_bin[stamp]
        if not all(corridor in corridor_rows for corridor in names):
            continue
        stamps.append(stamp)
        speeds.append([float(np.median([r["speed"] for r in corridor_rows[name]])) for name in names])
        free_flows.append([float(np.median([r["free_flow"] for r in corridor_rows[name]])) for name in names])
        rain_values = [r["rain"] for values in corridor_rows.values() for r in values if math.isfinite(r["rain"])]
        rainfall.append(float(np.median(rain_values)) if rain_values else float("nan"))

    if len(stamps) < 1000:
        raise RuntimeError(f"Seulement {len(stamps)} tranches complètes de 15 min; minimum requis : 1000.")
    if stamps[-1] - stamps[0] < timedelta(days=14):
        raise RuntimeError("Il faut au moins 14 jours de sondes locales complètes pour séparer les périodes.")
    if any((right - left) != timedelta(minutes=15) for left, right in zip(stamps, stamps[1:])):
        raise RuntimeError("La collecte comporte des trous temporels; relance la collecte continue avant entraînement.")
    return stamps, np.asarray(speeds, dtype=np.float32), np.asarray(free_flows, dtype=np.float32), np.asarray(rainfall, dtype=np.float32)


def _adjacency() -> torch.Tensor:
    coords = np.asarray([
        [c["lat"] * 110574.0, c["lon"] * 111320.0 * math.cos(math.radians(5.35))]
        for c in ABIDJAN_VITAL_CORRIDORS
    ], dtype=np.float32)
    distance = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    adj = np.eye(len(coords), dtype=np.float32)
    for node in range(len(coords)):
        neighbors = np.argsort(distance[node])[1:4]
        adj[node, neighbors] = 1.0
        adj[neighbors, node] = 1.0
    degree = adj.sum(axis=1)
    inv_sqrt = np.diag(np.power(degree, -0.5))
    return torch.tensor(inv_sqrt @ adj @ inv_sqrt, dtype=torch.float32)


def _make_features(stamps: list[datetime], speeds: np.ndarray, free_flows: np.ndarray, rain: np.ndarray):
    mean = float(speeds.mean())
    std = max(float(speeds.std()), 1e-3)
    rows = []
    for idx, stamp in enumerate(stamps):
        hour = stamp.hour + stamp.minute / 60.0
        day = stamp.weekday()
        norm_speed = (speeds[idx] - mean) / std
        ratio = speeds[idx] / np.maximum(free_flows[idx], 1.0)
        rain_known = math.isfinite(float(rain[idx]))
        rain_value = min(float(rain[idx]), 20.0) / 20.0 if rain_known else 0.0
        rain_feature = np.full(speeds.shape[1], rain_value, dtype=np.float32)
        rain_available = np.full(speeds.shape[1], float(rain_known), dtype=np.float32)
        hour_sin = np.full(speeds.shape[1], math.sin(2 * math.pi * hour / 24), dtype=np.float32)
        hour_cos = np.full(speeds.shape[1], math.cos(2 * math.pi * hour / 24), dtype=np.float32)
        day_sin = np.full(speeds.shape[1], math.sin(2 * math.pi * day / 7), dtype=np.float32)
        day_cos = np.full(speeds.shape[1], math.cos(2 * math.pi * day / 7), dtype=np.float32)
        rows.append(np.stack((norm_speed, ratio, rain_feature, rain_available, hour_sin, hour_cos, day_sin, day_cos), axis=-1))
    return np.asarray(rows, dtype=np.float32), (mean, std)


def _windows(features: np.ndarray, target: np.ndarray, train_end: int, val_end: int):
    groups = {"train": (0, train_end), "validation": (train_end, val_end), "test": (val_end, len(features))}
    result = {}
    for name, (start, stop) in groups.items():
        xs, ys = [], []
        for i in range(max(0, start - SEQ_LEN), stop - SEQ_LEN - HORIZON + 1):
            if i < start and name != "train":
                continue
            if i + SEQ_LEN < start or i + SEQ_LEN + HORIZON > stop:
                continue
            xs.append(features[i:i + SEQ_LEN])
            ys.append(target[i + SEQ_LEN:i + SEQ_LEN + HORIZON])
        if not xs:
            raise RuntimeError(f"Pas assez de fenêtres pour le jeu {name}.")
        result[name] = (torch.tensor(np.asarray(xs)), torch.tensor(np.asarray(ys)))
    return result


def _mae(pred: torch.Tensor, true: torch.Tensor, mean: float, std: float) -> float:
    return float(torch.mean(torch.abs((pred * std + mean) - (true * std + mean))).item())


def train(epochs: int = 50, max_temp_c: int = 78, batch_size: int = 8) -> dict:
    device = _assert_power_and_gpu(max_temp_c)
    stamps, speeds, free_flows, rain = _load_complete_bins(ABIDJAN_TRAFFIC_PROBES_PATH)
    features, (mean, std) = _make_features(stamps, speeds, free_flows, rain)
    norm_targets = (speeds - mean) / std
    train_end, val_end = int(len(stamps) * 0.70), int(len(stamps) * 0.85)
    splits = _windows(features, norm_targets, train_end, val_end)
    adj = _adjacency().to(device)

    model = PulseSTGCN(in_features=FEATURE_COUNT, hidden_channels=16, seq_len=SEQ_LEN, horizon=HORIZON).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-3)
    criterion = nn.HuberLoss(delta=1.0)
    best_val, best_epoch, stale = float("inf"), 0, 0
    patience = 8
    generator = torch.Generator().manual_seed(42)
    train_x, train_y = splits["train"]
    for epoch in range(1, epochs + 1):
        torch.cuda.synchronize(device)
        _assert_power_and_gpu(max_temp_c)
        model.train()
        permutation = torch.randperm(len(train_x), generator=generator)
        loss_sum = 0.0
        for indices in permutation.split(batch_size):
            x = train_x[indices].to(device)
            y = train_y[indices].to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, adj), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            loss_sum += float(loss.detach().item()) * len(indices)

        model.eval()
        vx, vy = splits["validation"]
        with torch.no_grad():
            val_pred = torch.cat([model(x.to(device), adj).cpu() for x in vx.split(batch_size)])
            val_loss = float(criterion(val_pred, vy).item())
        print(f"epoch={epoch:02d} train_huber={loss_sum / len(train_x):.4f} val_huber={val_loss:.4f}", flush=True)
        if val_loss < best_val:
            best_val, best_epoch, stale = val_loss, epoch, 0
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), WEIGHTS_PATH)
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model.eval()
    test_x, test_y = splits["test"]
    with torch.no_grad():
        pred = torch.cat([model(x.to(device), adj).cpu() for x in test_x.split(batch_size)])
    test_mae = _mae(pred, test_y, mean, std)
    persistence = torch.cat([
        x[:, -1:, :, 0].expand(-1, HORIZON, -1)
        for x, _ in [(test_x, test_y)]
    ])
    persistence_mae = _mae(persistence, test_y, mean, std)

    metadata = {
        "city": "Abidjan",
        "source": "TomTom Flow Segment Data collected by PulseGraph",
        "corridors": [c["name"] for c in ABIDJAN_VITAL_CORRIDORS],
        "corridor_coordinates": [[c["lat"], c["lon"]] for c in ABIDJAN_VITAL_CORRIDORS],
        "free_flow_mean_kmh_by_corridor": [float(value) for value in free_flows.mean(axis=0)],
        "sequence_minutes": SEQ_LEN * 15,
        "horizon_minutes": HORIZON * 15,
        "feature_names": ["speed_norm", "speed_free_flow_ratio", "rain_norm", "rain_available", "hour_sin", "hour_cos", "weekday_sin", "weekday_cos"],
        "speed_mean_kmh": mean,
        "speed_std_kmh": std,
        "train_start_utc": stamps[0].isoformat(),
        "train_end_utc": stamps[train_end - 1].isoformat(),
        "validation_end_utc": stamps[val_end - 1].isoformat(),
        "latest_sample_utc": stamps[-1].isoformat(),
        "sampled_15m_bins": len(stamps),
        "best_epoch": best_epoch,
        "device": torch.cuda.get_device_name(0),
    }
    metrics = {
        "test_mae_kmh": round(test_mae, 3),
        "persistence_baseline_mae_kmh": round(persistence_mae, 3),
        "beats_persistence_baseline": test_mae < persistence_mae,
        "test_samples": int(len(test_x)),
    }
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"metadata": metadata, "metrics": metrics}, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-temp-c", type=int, default=78)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, max_temp_c=args.max_temp_c)


if __name__ == "__main__":
    main()
