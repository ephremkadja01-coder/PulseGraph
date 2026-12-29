from pulsegraph.routing.spatial_index import nearest_node_fast
import heapq
import math
import json
import networkx as nx
import osmnx as ox
from pulsegraph.config import ABIDJAN_TRANSIT_FEATURES_PATH, CENTRALITY_PATH
from pulsegraph.routing.context_engine import (
    ABIDJAN_TOLL_BRIDGES,
    VEHICLE_PROFILES,
    compute_gbaka_friction_factor,
)
from pulsegraph.routing.road_condition import get_edge_road_penalty, is_edge_physically_passable


def load_centrality_scores() -> dict[str, float]:
    if CENTRALITY_PATH.exists():
        with open(CENTRALITY_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("full_scores", {})
    return {}


def precompute_graph_intelligence(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """
    Pre-calcule en memoire sur chaque arete d'Abidjan :
    - norm_bc : centralite d'intermediarite normalisee [0..1]
    - gbaka_friction : exposition aux arrets anarchiques gbaka/woro-woro [0..1]
    - is_shortcut_road : voie secondaire/tertiaire de degagement interne
    """
    if G.graph.get("pg_indexed"):
        return G

    centrality_scores = load_centrality_scores()
    max_bc = max(centrality_scores.values()) if centrality_scores else 1.0
    transit_edges = {}
    if ABIDJAN_TRANSIT_FEATURES_PATH.is_file():
        try:
            with ABIDJAN_TRANSIT_FEATURES_PATH.open("r", encoding="utf-8") as f:
                transit_edges = json.load(f).get("edges", {})
        except (OSError, ValueError):
            transit_edges = {}

    for u, v, _, data in G.edges(keys=True, data=True):
        mid_lat = 0.5 * (float(G.nodes[u]["y"]) + float(G.nodes[v]["y"]))
        mid_lon = 0.5 * (float(G.nodes[u]["x"]) + float(G.nodes[v]["x"]))
        bc_raw = centrality_scores.get(f"{u}->{v}", 0.0)
        hw = str(data.get("highway", "")).lower()

        data["norm_bc"] = (bc_raw / max_bc) if max_bc > 0 else 0.0
        data["gbaka_friction"] = compute_gbaka_friction_factor(mid_lat, mid_lon)
        transit = transit_edges.get(f"{u}->{v}", {})
        data["gbaka_route_count"] = int(transit.get("gbaka_route_count", 0))
        data["woro_route_count"] = int(transit.get("woro_route_count", 0))
        data["informal_stop_count"] = int(transit.get("informal_stop_count", 0))
        # The 2021 GTFS describes route exposure, not measured traffic volume.
        # Keep its influence bounded until local speed observations calibrate it.
        route_exposure = min(1.0, math.log1p(data["gbaka_route_count"] + data["woro_route_count"]) / math.log(16.0))
        stop_exposure = min(1.0, data["informal_stop_count"] / 3.0)
        data["gbaka_friction"] = max(
            data["gbaka_friction"], 0.25 * route_exposure + 0.20 * stop_exposure
        )
        data["is_shortcut_road"] = ("tertiary" in hw) or ("unclassified" in hw)

    G.graph["pg_indexed"] = True
    return G


def snap_gps_to_directed_node(
    G: nx.MultiDiGraph,
    lat: float,
    lon: float,
    is_origin: bool = True,
    max_snap_distance_m: float = 150.0,
) -> int:
    best_node, dist_m = nearest_node_fast(G, lat, lon)
    if dist_m > max_snap_distance_m:
        raise ValueError(f"Point GPS hors rue carrossable ({round(dist_m)} m de la voie la plus proche).")
    return best_node
def is_toll_edge(edge_data: dict) -> bool:
    name = edge_data.get("name", "")
    if isinstance(name, list):
        name = " ".join(name)
    name_low = str(name).lower()
    return any(keyword in name_low for keyword in ABIDJAN_TOLL_BRIDGES)



def compute_abidjan_tidal_multiplier(
    u_lat: float, u_lon: float, v_lat: float, v_lon: float, departure_hour: int = 17
) -> float:
    dlat = v_lat - u_lat
    if 6 <= departure_hour <= 9 and dlat < -0.0005:
        return 1.22  # Flux pendulaire matin vers Plateau / Zone 4 / Port
    if 16 <= departure_hour <= 20 and dlat > 0.0005:
        return 1.25  # Flux retour soir vers Cocody / Yopougon / Abobo
    return 1.0

def haversine_seconds(lat1: float, lon1: float, lat2: float, lon2: float, max_speed_kmh: float = 90.0) -> float:
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    dist_m = 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return dist_m / (max_speed_kmh / 3.6)


def compute_spatiotemporal_edge_cost(
    G: nx.MultiDiGraph,
    u: int,
    v: int,
    edge_data: dict,
    arrival_offset_sec: float,
    speed_multipliers: dict[int, float] | None,
    risk_aversion: float = 0.25,
    weather: str = "clear",
    vehicle_type: str = "car",
    hazard_multiplier: float = 1.0,
    departure_hour: int = 17,
) -> tuple[float, float, bool]:
    base_tt = float(edge_data.get("travel_time", 10.0))
    road_penalty, is_rough = get_edge_road_penalty(edge_data, weather=weather, vehicle_type=vehicle_type)
    tide_mult = 1.0 if speed_multipliers is None else compute_abidjan_tidal_multiplier(
        float(G.nodes[u]["y"]), float(G.nodes[u]["x"]),
        float(G.nodes[v]["y"]), float(G.nodes[v]["x"]),
        departure_hour=departure_hour,
    )
    effective_base_tt = base_tt * road_penalty * hazard_multiplier * tide_mult

    norm_bc = float(edge_data.get("norm_bc", 0.0))
    gbaka_f = float(edge_data.get("gbaka_friction", 0.0))
    lane_bonus = VEHICLE_PROFILES.get(vehicle_type, VEHICLE_PROFILES["car"]).get("lane_splitting_bonus", 1.0)

    junction_degree = G.in_degree(v) + G.out_degree(v)
    base_junction_delay = max(0, junction_degree - 2) * 3.5

    if not speed_multipliers:
        real_sec = effective_base_tt + base_junction_delay
        decision_sec = real_sec * (1.0 + risk_aversion * norm_bc)
        return decision_sec, real_sec, is_rough

    max_slot = max(speed_multipliers.keys())
    slot = min(int(arrival_offset_sec // 900), max_slot)
    temporal_factor = speed_multipliers.get(slot, 1.0)

    congestion_drop = max(0.0, 1.0 - temporal_factor)
    # Sensibilite combinee : goulots topologiques (ponts) + hubs gbaka/woro-woro
    spatial_penalty = 1.0 + (1.8 * norm_bc) + (1.4 * gbaka_f)
    raw_factor = max(1.0 - (congestion_drop * spatial_penalty), 0.15)

    # Avantage moto dans les bouchons : la moto se faufile quand le trafic ralentit
    if congestion_drop > 0.10 and lane_bonus > 1.0:
        effective_factor = min(1.0, raw_factor * (1.0 + (lane_bonus - 1.0) * congestion_drop * 1.5))
    else:
        effective_factor = raw_factor

    real_sec = (effective_base_tt / effective_factor) + (base_junction_delay / max(effective_factor, 0.35))
    decision_sec = real_sec * (1.0 + risk_aversion * (norm_bc + 0.5 * gbaka_f))
    return decision_sec, real_sec, is_rough


def time_dependent_astar(
    G: nx.MultiDiGraph,
    source: int,
    target: int,
    speed_multipliers: dict[int, float] | None = None,
    blocked_edges: set[tuple[int, int]] | None = None,
    centrality_scores: dict[str, float] | None = None,
    risk_aversion: float = 0.25,
    avoid_tolls: bool = False,
    avoid_bad_roads: bool = False,
    weather: str = "clear",
    vehicle_type: str = "car",
    hazard_penalties: dict[tuple[int, int], float] | None = None,
    departure_hour: int = 17,
) -> dict:
    precompute_graph_intelligence(G)
    blocked_edges = blocked_edges or set()
    hazard_penalties = hazard_penalties or {}

    target_lat = float(G.nodes[target]["y"])
    target_lon = float(G.nodes[target]["x"])

    open_heap = [(0.0, 0.0, source)]
    decision_scores = {source: 0.0}
    real_times = {source: 0.0}
    came_from = {}

    while open_heap:
        _, curr_decision, u = heapq.heappop(open_heap)

        if u == target:
            break

        if curr_decision > decision_scores.get(u, float("inf")):
            continue

        curr_real_time = real_times[u]

        for v in G.successors(u):
            if (u, v) in blocked_edges:
                continue

            hz_mult = hazard_penalties.get((int(u), int(v)), 1.0)
            if hz_mult >= 99.0:
                continue

            best_dec = float("inf")
            best_real = float("inf")
            for _, edge_data in G[u][v].items():
                if not is_edge_physically_passable(edge_data):
                    continue
                if avoid_tolls and is_toll_edge(edge_data):
                    continue
                dec_tt, real_tt, is_rough = compute_spatiotemporal_edge_cost(
                    G, u, v, edge_data, curr_real_time, speed_multipliers,
                    risk_aversion, weather, vehicle_type, hz_mult, departure_hour
                )
                if avoid_bad_roads and is_rough:
                    continue
                if dec_tt < best_dec:
                    best_dec = dec_tt
                    best_real = real_tt

            if best_dec == float("inf"):
                continue

            tentative_dec = curr_decision + best_dec
            if tentative_dec < decision_scores.get(v, float("inf")):
                decision_scores[v] = tentative_dec
                real_times[v] = curr_real_time + best_real
                came_from[v] = u
                h = haversine_seconds(float(G.nodes[v]["y"]), float(G.nodes[v]["x"]), target_lat, target_lon, max_speed_kmh=55.0)
                heapq.heappush(open_heap, (tentative_dec + h, tentative_dec, v))

    if target not in real_times:
        return {
            "found": False, "path": [], "duration_sec": float("inf"), "duration_min": float("inf"),
            "distance_km": 0.0, "rough_road_km": 0.0, "shortcut_segments": 0, "risk_score": 1.0,
        }

    path = [target]
    while path[-1] != source:
        path.append(came_from[path[-1]])
    path.reverse()

    total_dist = 0.0
    rough_dist = 0.0
    shortcut_count = 0
    edge_risks = []
    for u, v in zip(path[:-1], path[1:]):
        edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        seg_len = float(edge_data.get("length", 0.0))
        total_dist += seg_len
        if edge_data.get("is_shortcut_road"):
            shortcut_count += 1
        _, is_rough = get_edge_road_penalty(edge_data, weather=weather, vehicle_type=vehicle_type)
        if is_rough:
            rough_dist += seg_len
        edge_risks.append(float(edge_data.get("norm_bc", 0.0)))

    avg_risk = round(min(sum(edge_risks) / max(len(edge_risks), 1), 1.0), 3)
    final_sec = real_times[target]

    return {
        "found": True,
        "path": path,
        "duration_sec": round(final_sec, 1),
        "duration_min": round(final_sec / 60.0, 1),
        "distance_km": round(total_dist / 1000.0, 2),
        "rough_road_km": round(rough_dist / 1000.0, 2),
        "shortcut_segments": shortcut_count,
        "risk_score": avg_risk,
    }


def evaluate_fixed_path_under_real_traffic(
    G: nx.MultiDiGraph,
    path: list[int],
    real_speed_multipliers: dict[int, float],
    centrality_scores: dict[str, float] | None = None,
    weather: str = "clear",
    vehicle_type: str = "car",
    hazard_penalties: dict[tuple[int, int], float] | None = None,
) -> float:
    precompute_graph_intelligence(G)
    if len(path) < 2:
        return float("inf")
    hazard_penalties = hazard_penalties or {}

    elapsed_sec = 0.0
    for u, v in zip(path[:-1], path[1:]):
        if not G.has_edge(u, v):
            return float("inf")
        edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        hz_mult = hazard_penalties.get((int(u), int(v)), 1.0)
        _, real_tt, _ = compute_spatiotemporal_edge_cost(
            G, u, v, edge_data, elapsed_sec, real_speed_multipliers,
            risk_aversion=0.0, weather=weather, vehicle_type=vehicle_type, hazard_multiplier=hz_mult
        )
        elapsed_sec += real_tt
    return round(elapsed_sec / 60.0, 1)
