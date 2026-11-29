import heapq
import math
import json
import networkx as nx
import osmnx as ox
from pulsegraph.config import CENTRALITY_PATH
from pulsegraph.routing.context_engine import ABIDJAN_TOLL_BRIDGES


def load_centrality_scores() -> dict[str, float]:
    if CENTRALITY_PATH.exists():
        with open(CENTRALITY_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("full_scores", {})
    return {}


def snap_gps_to_directed_node(G: nx.MultiDiGraph, lat: float, lon: float, is_origin: bool = True) -> int:
    """
    Accroche intelligemment une coordonnee GPS au bon sens de circulation
    via l'arete orientee la plus proche.
    """
    try:
        u, v, _ = ox.distance.nearest_edges(G, lon, lat)
        return int(v) if is_origin else int(u)
    except Exception:
        return int(ox.distance.nearest_nodes(G, lon, lat))


def is_toll_edge(edge_data: dict) -> bool:
    name = edge_data.get("name", "")
    if isinstance(name, list):
        name = " ".join(name)
    name_low = str(name).lower()
    return any(keyword in name_low for keyword in ABIDJAN_TOLL_BRIDGES)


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
    centrality_scores: dict[str, float],
    max_centrality: float,
    risk_aversion: float = 0.25,
) -> tuple[float, float]:
    base_tt = float(edge_data.get("travel_time", 10.0))
    edge_key = f"{u}->{v}"
    norm_bc = (centrality_scores.get(edge_key, 0.0) / max_centrality) if max_centrality > 0 else 0.0

    junction_degree = G.in_degree(v) + G.out_degree(v)
    base_junction_delay = max(0, junction_degree - 2) * 3.5

    if not speed_multipliers:
        real_sec = base_tt + base_junction_delay
        decision_sec = real_sec * (1.0 + risk_aversion * norm_bc)
        return decision_sec, real_sec

    max_slot = max(speed_multipliers.keys())
    slot = min(int(arrival_offset_sec // 900), max_slot)
    temporal_factor = speed_multipliers.get(slot, 1.0)

    congestion_drop = max(0.0, 1.0 - temporal_factor)
    spatial_penalty = 1.0 + 1.8 * norm_bc
    effective_factor = max(1.0 - (congestion_drop * spatial_penalty), 0.15)

    real_sec = (base_tt / effective_factor) + (base_junction_delay / max(temporal_factor, 0.35))
    decision_sec = real_sec * (1.0 + risk_aversion * norm_bc)
    return decision_sec, real_sec


def time_dependent_astar(
    G: nx.MultiDiGraph,
    source: int,
    target: int,
    speed_multipliers: dict[int, float] | None = None,
    blocked_edges: set[tuple[int, int]] | None = None,
    centrality_scores: dict[str, float] | None = None,
    risk_aversion: float = 0.25,
    avoid_tolls: bool = False,
) -> dict:
    blocked_edges = blocked_edges or set()
    centrality_scores = centrality_scores if centrality_scores is not None else load_centrality_scores()
    max_bc = max(centrality_scores.values()) if centrality_scores else 1.0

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

            best_dec = float("inf")
            best_real = float("inf")
            for _, edge_data in G[u][v].items():
                if avoid_tolls and is_toll_edge(edge_data):
                    continue
                dec_tt, real_tt = compute_spatiotemporal_edge_cost(
                    G, u, v, edge_data, curr_real_time, speed_multipliers, centrality_scores, max_bc, risk_aversion
                )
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
                h = haversine_seconds(float(G.nodes[v]["y"]), float(G.nodes[v]["x"]), target_lat, target_lon)
                heapq.heappush(open_heap, (tentative_dec + h, tentative_dec, v))

    if target not in real_times:
        return {"found": False, "path": [], "duration_sec": float("inf"), "duration_min": float("inf"), "distance_km": 0.0, "risk_score": 1.0}

    path = [target]
    while path[-1] != source:
        path.append(came_from[path[-1]])
    path.reverse()

    total_dist = 0.0
    edge_risks = []
    for u, v in zip(path[:-1], path[1:]):
        edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        total_dist += float(edge_data.get("length", 0.0))
        edge_risks.append(centrality_scores.get(f"{u}->{v}", 0.0) / max_bc)

    avg_risk = round(min(sum(edge_risks) / max(len(edge_risks), 1), 1.0), 3)
    final_sec = real_times[target]

    return {
        "found": True,
        "path": path,
        "duration_sec": round(final_sec, 1),
        "duration_min": round(final_sec / 60.0, 1),
        "distance_km": round(total_dist / 1000.0, 2),
        "risk_score": avg_risk,
    }


def evaluate_fixed_path_under_real_traffic(
    G: nx.MultiDiGraph,
    path: list[int],
    real_speed_multipliers: dict[int, float],
    centrality_scores: dict[str, float] | None = None,
) -> float:
    if len(path) < 2:
        return float("inf")
    centrality_scores = centrality_scores if centrality_scores is not None else load_centrality_scores()
    max_bc = max(centrality_scores.values()) if centrality_scores else 1.0

    elapsed_sec = 0.0
    for u, v in zip(path[:-1], path[1:]):
        if not G.has_edge(u, v):
            return float("inf")
        edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        _, real_tt = compute_spatiotemporal_edge_cost(
            G, u, v, edge_data, elapsed_sec, real_speed_multipliers, centrality_scores, max_bc, risk_aversion=0.0
        )
        elapsed_sec += real_tt
    return round(elapsed_sec / 60.0, 1)
