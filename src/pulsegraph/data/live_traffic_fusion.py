import csv
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
import httpx
import networkx as nx
from pulsegraph.config import ABIDJAN_TRAFFIC_PROBES_PATH
from pulsegraph.routing.realtime_tracker import ingest_gps_probe

# 15 corridors vitaux d'Abidjan surveilles en continu
ABIDJAN_VITAL_CORRIDORS = [
    {"name": "Pont De Gaulle (Sens Plateau -> Treichville)", "lat": 5.3135, "lon": -4.0145, "heading": 165.0},
    {"name": "Pont FHB (Sens Treichville -> Plateau)", "lat": 5.3150, "lon": -4.0215, "heading": 345.0},
    {"name": "Pont HKB (Sens Cocody -> Marcory)", "lat": 5.3210, "lon": -3.9870, "heading": 160.0},
    {"name": "Carrefour Indénié", "lat": 5.3355, "lon": -4.0135, "heading": 20.0},
    {"name": "Adjamé Liberté / Gare", "lat": 5.3568, "lon": -4.0225, "heading": 0.0},
    {"name": "Yopougon Carrefour Siporex", "lat": 5.3468, "lon": -4.0672, "heading": 95.0},
    {"name": "Boulevard VGE (Marcory Cap Sud)", "lat": 5.3025, "lon": -3.9942, "heading": 110.0},
    {"name": "Boulevard Latrille (Cocody St-Jean)", "lat": 5.3444, "lon": -4.0018, "heading": 35.0},
    {"name": "Carrefour Riviera 2", "lat": 5.3496, "lon": -3.9786, "heading": 80.0},
    {"name": "Abobo Rond-point Mairie", "lat": 5.4168, "lon": -4.0162, "heading": 180.0},
]

_WEATHER_CACHE = {
    "weather": "unknown", "temp_c": None, "rain_mm": None, "ts": 0.0,
    "available": False,
}
_PROBE_WRITE_LOCK = threading.Lock()
_PROBE_FIELDS = (
    "observed_at_utc", "corridor", "latitude", "longitude", "heading_deg",
    "current_speed_kmh", "free_flow_speed_kmh", "confidence", "rain_mm",
    "temperature_c", "weather_source",
)


def _append_traffic_probe(row: dict) -> None:
    path: Path = ABIDJAN_TRAFFIC_PROBES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with _PROBE_WRITE_LOCK:
        needs_header = not path.exists() or path.stat().st_size == 0
        with path.open("a", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=_PROBE_FIELDS)
            if needs_header:
                writer.writeheader()
            writer.writerow(row)


async def fetch_live_abidjan_weather() -> dict:
    """
    Recupere la meteo en temps reel sur Abidjan via Open-Meteo (gratuit, sans cle API)
    et la convertit en profil PulseGraph ('clear', 'light_rain', 'heavy_rain').
    """
    now = time.time()
    if (now - _WEATHER_CACHE["ts"]) < 600.0 and _WEATHER_CACHE["ts"] > 0:
        return _WEATHER_CACHE

    url = "https://api.open-meteo.com/v1/forecast"
    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            r = await client.get(url, params={
                "latitude": 5.35,
                "longitude": -4.0,
                "current": "temperature_2m,precipitation,rain,showers,wind_speed_10m",
                "timezone": "Africa/Abidjan",
            })
            r.raise_for_status()
            if r.status_code == 200:
                cur = r.json().get("current", {})
                rain = float(cur.get("rain", cur.get("precipitation", 0.0)))
                temp = float(cur["temperature_2m"])
                profile = "heavy_rain" if rain >= 4.0 else ("light_rain" if rain >= 0.3 else "clear")
                _WEATHER_CACHE.update({
                    "weather": profile, "temp_c": temp, "rain_mm": rain,
                    "wind_kmh": cur.get("wind_speed_10m"), "ts": now,
                    "available": True,
                })
    except Exception:
        # Keep the last successful observation if the provider is temporarily down.
        if not _WEATHER_CACHE["available"]:
            _WEATHER_CACHE.update({"weather": "unknown", "ts": now})
    return _WEATHER_CACHE


async def sync_external_tomtom_flow(G: nx.MultiDiGraph) -> int:
    """
    Si TOMTOM_API_KEY est configure, interroge les vitesses reelles sur les corridors
    d'Abidjan et les injecte dans LIVE_TELEMETRY_STORE.
    """
    api_key = os.getenv("TOMTOM_API_KEY", "")
    if not api_key:
        return 0

    injected = 0
    weather = await fetch_live_abidjan_weather()
    async with httpx.AsyncClient(timeout=5.0) as client:
        for c in ABIDJAN_VITAL_CORRIDORS:
            url = "https://api.tomtom.com/traffic/services/4/flowSegmentData/absolute/10/json"
            try:
                resp = await client.get(url, params={
                    "point": f"{c['lat']},{c['lon']}",
                    "unit": "KMPH",
                    "key": api_key,
                })
                resp.raise_for_status()
                if resp.status_code == 200:
                    seg = resp.json().get("flowSegmentData", {})
                    cur_speed = float(seg.get("currentSpeed", 0.0))
                    if cur_speed > 0:
                        ingest_gps_probe(G, c["lat"], c["lon"], cur_speed, heading_deg=c["heading"])
                        _append_traffic_probe({
                            "observed_at_utc": datetime.now(timezone.utc).isoformat(),
                            "corridor": c["name"],
                            "latitude": c["lat"],
                            "longitude": c["lon"],
                            "heading_deg": c["heading"],
                            "current_speed_kmh": cur_speed,
                            "free_flow_speed_kmh": seg.get("freeFlowSpeed", ""),
                            "confidence": seg.get("confidence", ""),
                            "rain_mm": weather.get("rain_mm", ""),
                            "temperature_c": weather.get("temp_c", ""),
                            "weather_source": "open-meteo" if weather.get("available") else "unavailable",
                        })
                        injected += 1
            except Exception:
                continue
    return injected


def inject_abidjan_rush_simulation(G: nx.MultiDiGraph, intensity: str = "heavy") -> int:
    """
    Injecte un scenario realiste de congestion sur les points noirs d'Abidjan
    pour tester le reroutage temps reel sans attendre des milliers d'utilisateurs.
    """
    jam_speed = 6.5 if intensity == "heavy" else 14.0
    for c in ABIDJAN_VITAL_CORRIDORS[:6]:
        ingest_gps_probe(G, c["lat"], c["lon"], jam_speed, heading_deg=c["heading"])
    return 6
