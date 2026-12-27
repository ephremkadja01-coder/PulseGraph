import osmnx as ox
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import json
from datetime import datetime
from pulsegraph.config import INTERIM_GRAPH_PATH, PROCESSED_DIR
from pulsegraph.routing.dynamic_astar import snap_gps_to_directed_node, precompute_graph_intelligence
from pulsegraph.routing.spatial_index import get_graph_kdtree
from pulsegraph.routing.abidjan_places import search_abidjan_places
from pulsegraph.data.live_traffic_fusion import (
    fetch_live_abidjan_weather,
    sync_external_tomtom_flow,
    inject_abidjan_rush_simulation,
)
from pulsegraph.routing.vrp_optimizer import optimize_multi_drop_delivery
from pulsegraph.routing.vision_route_optimizer import PulseGraphRouter
from pulsegraph.routing.context_engine import ABIDJAN_LANDMARKS, VEHICLE_PROFILES, WEATHER_PROFILES, predict_speed_multipliers_from_stgcn
from pulsegraph.routing.realtime_tracker import (
    LIVE_TELEMETRY_STORE,
    get_live_telemetry_penalties,
    step_realtime_navigation,
    extract_turn_by_turn_instructions,
)

app = FastAPI(title="PulseGraph Abidjan Mobility & Delivery AI", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

print("Chargement et indexation du graphe routier d'Abidjan...")
G_ABIDJAN = precompute_graph_intelligence(ox.load_graphml(INTERIM_GRAPH_PATH))
get_graph_kdtree(G_ABIDJAN)
predict_speed_multipliers_from_stgcn(18, "heavy_rain")
predict_speed_multipliers_from_stgcn(19, "heavy_rain")
print(f"Graphe pret : {G_ABIDJAN.number_of_nodes()} noeuds, {G_ABIDJAN.number_of_edges()} aretes.")
PULSE_GRAPH_ROUTER = PulseGraphRouter(G_ABIDJAN)

HAZARDS_FILE = PROCESSED_DIR / "live_hazards.json"

def _load_hazards() -> list[dict]:
    if HAZARDS_FILE.exists():
        try:
            return json.loads(HAZARDS_FILE.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []

def _save_hazards() -> None:
    HAZARDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    HAZARDS_FILE.write_text(json.dumps(LIVE_HAZARDS, ensure_ascii=False, indent=2), encoding="utf-8")

LIVE_HAZARDS: list[dict] = _load_hazards()


class Waypoint(BaseModel):
    lat: float
    lon: float
    label: str = "Point sélectionné"


class HazardReport(BaseModel):
    lat: float
    lon: float
    hazard_type: str = "pothole"
    description: str = "Signalement terrain"


class RouteRequest(BaseModel):
    origin: Waypoint
    destinations: list[Waypoint] = Field(..., min_length=1, max_length=8)
    departure_hour: int = Field(17, ge=0, le=23)
    weather: str = "clear"
    vehicle_type: str = "car"
    avoid_tolls: bool = False
    avoid_bad_roads: bool = False
    blocked_corridor: str | None = None


class VisionRoadObservation(BaseModel):
    observation_id: str
    captured_at: datetime
    lat: float = Field(..., ge=-90, le=90)
    lon: float = Field(..., ge=-180, le=180)
    class_name: str
    confidence: float | None = Field(None, ge=0, le=1)
    heading_deg: float | None = Field(None, ge=0, le=360)
    confirmed: bool = False


class VisionAwareRouteRequest(BaseModel):
    origin: Waypoint
    destination: Waypoint
    observations: list[VisionRoadObservation] = Field(default_factory=list, max_length=500)
    departure_hour: int = Field(17, ge=0, le=23)
    weather: str = "clear"
    vehicle_type: str = "car"
    avoid_tolls: bool = False
    avoid_bad_roads: bool = False
    blocked_corridor: str | None = None


class NavigationStepRequest(BaseModel):
    current_lat: float
    current_lon: float
    observed_speed_kmh: float = Field(30.0, ge=0.0, le=130.0)
    heading_deg: float | None = Field(None, ge=0.0, le=360.0)
    current_route_nodes: list[int] = Field(default_factory=list)
    target_node: int
    departure_hour: int = Field(17, ge=0, le=23)
    weather: str = "clear"
    vehicle_type: str = "car"
    avoid_tolls: bool = False
    avoid_bad_roads: bool = False
    min_gain_minutes: float = 2.0


def _nodes_to_latlon(node_ids: list[int]) -> list[list[float]]:
    return [
        [float(G_ABIDJAN.nodes[nid]["y"]), float(G_ABIDJAN.nodes[nid]["x"])]
        for nid in node_ids
        if nid in G_ABIDJAN.nodes
    ]


def _get_blocked_and_hazards(corridor_key: str | None) -> tuple[set[tuple[int, int]], dict[tuple[int, int], float]]:
    blocked = set()
    hazards_map = get_live_telemetry_penalties(G_ABIDJAN)

    keywords = {
        "4e_pont": "4ᵉ pont",
        "hkb": "pont henri konan bédié",
        "autoroute_nord": "autoroute du nord",
        "vge": "giscard d'estaing",
    }
    if corridor_key and corridor_key in keywords:
        kw = keywords[corridor_key]
        for u, v, data in G_ABIDJAN.edges(data=True):
            name = data.get("name", "")
            if isinstance(name, list):
                name = " ".join(name)
            if kw in str(name).lower():
                blocked.add((int(u), int(v)))

    multipliers = {"pothole": 2.4, "flood": 3.5, "accident": 4.0, "blocked": 99.0}
    for hz in LIVE_HAZARDS:
        mult = multipliers.get(hz["hazard_type"], 2.5)
        try:
            u, v, _ = ox.distance.nearest_edges(G_ABIDJAN, hz["lon"], hz["lat"])
            if mult >= 99.0:
                blocked.add((int(u), int(v)))
                blocked.add((int(v), int(u)))
            else:
                hazards_map[(int(u), int(v))] = max(hazards_map.get((int(u), int(v)), 1.0), mult)
                hazards_map[(int(v), int(u))] = max(hazards_map.get((int(v), int(u)), 1.0), mult)
        except Exception:
            pass

    return blocked, hazards_map


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "nodes": G_ABIDJAN.number_of_nodes(),
        "edges": G_ABIDJAN.number_of_edges(),
        "active_hazards": len(LIVE_HAZARDS),
        "live_probes": len(LIVE_TELEMETRY_STORE),
    }


@app.get("/api/landmarks")
def get_landmarks():
    return {
        "landmarks": ABIDJAN_LANDMARKS,
        "vehicles": VEHICLE_PROFILES,
        "weathers": WEATHER_PROFILES,
        "live_hazards": LIVE_HAZARDS,
    }


@app.post("/api/report-hazard")
def report_hazard(report: HazardReport):
    entry = {
        "id": len(LIVE_HAZARDS) + 1,
        "lat": report.lat,
        "lon": report.lon,
        "hazard_type": report.hazard_type,
        "description": report.description,
    }
    LIVE_HAZARDS.append(entry)
    _save_hazards()
    return {"status": "recorded", "hazard": entry, "total_hazards": len(LIVE_HAZARDS)}


@app.delete("/api/hazards")
def clear_hazards():
    LIVE_HAZARDS.clear()
    _save_hazards()
    LIVE_TELEMETRY_STORE.clear()
    return {"status": "cleared"}


@app.post("/api/route")
def compute_route(req: RouteRequest):
    try:
        origin_node = snap_gps_to_directed_node(G_ABIDJAN, req.origin.lat, req.origin.lon, is_origin=True)
        dest_nodes = [
            snap_gps_to_directed_node(G_ABIDJAN, d.lat, d.lon, is_origin=False) for d in req.destinations
        ]
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if not dest_nodes:
        raise HTTPException(status_code=400, detail="Aucune destination valide.")

    blocked, hazards_map = _get_blocked_and_hazards(req.blocked_corridor)
    service_time = 3.5 if len(dest_nodes) > 1 else 0.0

    result = optimize_multi_drop_delivery(
        G=G_ABIDJAN,
        depot_node=origin_node,
        dropoff_nodes=dest_nodes,
        blocked_edges=blocked,
        departure_hour=req.departure_hour,
        weather=req.weather,
        vehicle_type=req.vehicle_type,
        service_time_min=service_time,
        avoid_tolls=req.avoid_tolls,
        avoid_bad_roads=req.avoid_bad_roads,
        hazard_penalties=hazards_map,
    )

    full_path = result.get("full_path", [])
    result["route_coords"] = _nodes_to_latlon(full_path)
    result["turn_by_turn"] = extract_turn_by_turn_instructions(G_ABIDJAN, full_path)
    result["target_node"] = result["ordered_stops"][-1] if result.get("ordered_stops") else dest_nodes[-1]

    if "safe_bypass_option" in result:
        result["safe_bypass_option"]["route_coords"] = _nodes_to_latlon(
            result["safe_bypass_option"].get("full_path", [])
        )
    result["blocked_edges_count"] = len(blocked)
    result["active_hazards_count"] = len(LIVE_HAZARDS) + len(LIVE_TELEMETRY_STORE)
    return result


@app.post("/api/route/vision-aware")
def compute_vision_aware_route(req: VisionAwareRouteRequest):
    """Rank routes using graph costs plus timestamped, geolocated road observations."""
    try:
        blocked, hazard_penalties = _get_blocked_and_hazards(req.blocked_corridor)
        return PULSE_GRAPH_ROUTER.plan_routes(
            origin={"lat": req.origin.lat, "lon": req.origin.lon},
            destination={"lat": req.destination.lat, "lon": req.destination.lon},
            observations=[observation.model_dump() for observation in req.observations],
            departure_hour=req.departure_hour,
            weather=req.weather,
            vehicle_type=req.vehicle_type,
            avoid_tolls=req.avoid_tolls,
            avoid_bad_roads=req.avoid_bad_roads,
            existing_hazard_penalties=hazard_penalties,
            existing_blocked_edges=blocked,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/navigation/step")
def navigation_step(req: NavigationStepRequest):
    step_res = step_realtime_navigation(
        G=G_ABIDJAN,
        current_lat=req.current_lat,
        current_lon=req.current_lon,
        observed_speed_kmh=req.observed_speed_kmh,
        current_route_nodes=req.current_route_nodes,
        target_node=req.target_node,
        heading_deg=req.heading_deg,
        departure_hour=req.departure_hour,
        weather=req.weather,
        vehicle_type=req.vehicle_type,
        avoid_tolls=req.avoid_tolls,
        avoid_bad_roads=req.avoid_bad_roads,
        min_gain_minutes=req.min_gain_minutes,
    )
    step_res["route_coords"] = _nodes_to_latlon(step_res.get("active_path", []))
    return step_res



class DriverTickRequest(BaseModel):
    current_lat: float
    current_lon: float
    dest_lat: float
    dest_lon: float
    observed_speed_kmh: float = Field(35.0, ge=0.0, le=140.0)
    heading_deg: float | None = Field(None, ge=0.0, le=360.0)
    active_route_nodes: list[int] = Field(default_factory=list)
    departure_hour: int = Field(17, ge=0, le=23)
    weather: str = "clear"
    vehicle_type: str = "car"
    avoid_tolls: bool = False
    avoid_bad_roads: bool = False


@app.post("/api/drive/tick")
def driver_realtime_tick(req: DriverTickRequest):
    dest_node = snap_gps_to_directed_node(G_ABIDJAN, req.dest_lat, req.dest_lon, is_origin=False)
    step_res = step_realtime_navigation(
        G=G_ABIDJAN,
        current_lat=req.current_lat,
        current_lon=req.current_lon,
        observed_speed_kmh=req.observed_speed_kmh,
        current_route_nodes=req.active_route_nodes,
        target_node=dest_node,
        heading_deg=req.heading_deg,
        departure_hour=req.departure_hour,
        weather=req.weather,
        vehicle_type=req.vehicle_type,
        avoid_tolls=req.avoid_tolls,
        avoid_bad_roads=req.avoid_bad_roads,
    )
    step_res["route_coords"] = _nodes_to_latlon(step_res.get("active_path", []))
    return step_res


@app.get("/api/places/search")
def search_places(q: str = "", limit: int = 8):
    return {"results": search_abidjan_places(q, limit=limit)}


@app.get("/api/weather/live")
async def get_abidjan_weather_live():
    return await fetch_live_abidjan_weather()


@app.post("/api/telemetry/sync-external")
async def sync_external_traffic():
    count = await sync_external_tomtom_flow(G_ABIDJAN)
    return {"status": "ok", "probes_injected": count}


@app.post("/api/telemetry/simulate-rush")
def simulate_abidjan_rush(intensity: str = "heavy"):
    count = inject_abidjan_rush_simulation(G_ABIDJAN, intensity=intensity)
    return {"status": "simulated", "corridors_congested": count, "intensity": intensity}

@app.get("/")
def root():
    return {"message": "PulseGraph API active."}
