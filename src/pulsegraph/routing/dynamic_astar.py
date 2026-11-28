import heapq
import math
import json
import networkx as nx
from pulsegraph.config import CENTRALITY_PATH


def load_centrality_scores() -> dict[str, float]:
    if CENTRALITY_PATH.exists():
        with open(CENTRALITY_PATH, "r", encoding="utf-8") as f:
            return json.load(f).get("full_scores", {})
    return {}


def haversine_seconds(lat1: float, lon1: float, lat2: float, lon2: float, max_speed_kmh: float = 90.0) -> float:
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    dist_m = 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return dist_m / (max_speed_kmh / 3.6)


def compute_spatiotemporal_edge_cost(
    edge_data: dict,
    edge_key: str,
    arrival_offset_sec: float,
    speed_multipliers: dict[int, float] | None,
    centrality_scores: dict[str, float],
    max_centrality: float,
) -> float:
    """
    Cout spatio-temporel intelligent :
    Combine la prediction temporelle ST-GCN (par tranche de 15 min) avec la vulnerabilite
    topologique de l'arete (Betweenness Centrality). Les axes critiques saturent plus vite
    en heure de pointe que les voies de degagement.
    """
    base_tt = float(edge_data.get("travel_time", 10.0))
    if not speed_multipliers:
        return base_tt

    max_slot = max(speed_multipliers.keys())
    slot = min(int(arrival_offset_sec // 900), max_slot)
    temporal_factor = speed_multipliers.get(slot, 1.0)

    # Sensibilite spatiale : plus la centralite de l'axe est elevee, plus la chute de vitesse est forte
    norm_bc = (centrality_scores.get(edge_key, 0.0) / max_centrality) if max_centrality > 0 else 0.0
    congestion_drop = max(0.0, 1.0 - temporal_factor)
    spatial_penalty = 1.0 + 1.8 * norm_bc  # Jusqu'a 2.8x plus sensible sur les ponts/autoroutes

    effective_factor = max(1.0 - (congestion_drop * spatial_penalty), 0.15)
    return base_tt / effective_factor


def time_dependent_astar(
    G: nx.MultiDiGraph,
    source: int,
    target: int,
    speed_multipliers: dict[int, float] | None = None,
    blocked_edges: set[tuple[int, int]] | None = None,
    centrality_scores: dict[str, float] | None = None,
) -> dict:
    """
    Algorithme A* Spatio-Temporel (Time-Dependent Shortest Path).
    """
    blocked_edges = blocked_edges or set()
    centrality_scores = centrality_scores if centrality_scores is not None else load_centrality_scores()
    max_bc = max(centrality_scores.values()) if centrality_scores else 1.0

    target_lat = float(G.nodes[target]["y"])
    target_lon = float(G.nodes[target]["x"])

    open_heap = [(0.0, 0.0, source)]
    g_scores = {source: 0.0}
    came_from = {}

    while open_heap:
        _, current_time, u = heapq.heappop(open_heap)

        if u == target:
            break

        if current_time > g_scores.get(u, float("inf")):
            continue

        for v in G.successors(u):
            if (u, v) in blocked_edges:
                continue

            edge_key = f"{u}->{v}"
            best_edge_tt = float("inf")
            for _, edge_data in G[u][v].items():
                tt = compute_spatiotemporal_edge_cost(
                    edge_data, edge_key, current_time, speed_multipliers, centrality_scores, max_bc
                )
                if tt < best_edge_tt:
                    best_edge_tt = tt

            tentative_time = current_time + best_edge_tt
            if tentative_time < g_scores.get(v, float("inf")):
                g_scores[v] = tentative_time
                came_from[v] = u
                h = haversine_seconds(float(G.nodes[v]["y"]), float(G.nodes[v]["x"]), target_lat, target_lon)
                heapq.heappush(open_heap, (tentative_time + h, tentative_time, v))

    if target not in g_scores:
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

    return {
        "found": True,
        "path": path,
        "duration_sec": round(g_scores[target], 1),
        "duration_min": round(g_scores[target] / 60.0, 1),
        "distance_km": round(total_dist / 1000.0, 2),
        "risk_score": avg_risk,
    }


def evaluate_fixed_path_under_real_traffic(
    G: nx.MultiDiGraph,
    path: list[int],
    real_speed_multipliers: dict[int, float],
    centrality_scores: dict[str, float] | None = None,
) -> float:
    """
    Evalue le temps reel (en minutes) que met un livreur suivant aveuglement un itineraire
    statique (GPS classique) lorsqu'il rencontre la congestion future reelle.
    """
    centrality_scores = centrality_scores if centrality_scores is not None else load_centrality_scores()
    max_bc = max(centrality_scores.values()) if centrality_scores else 1.0

    elapsed_sec = 0.0
    for u, v in zip(path[:-1], path[1:]):
        edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        elapsed_sec += compute_spatiotemporal_edge_cost(
            edge_data, f"{u}->{v}", elapsed_sec, real_speed_multipliers, centrality_scores, max_bc
        )
    return round(elapsed_sec / 60.0, 1)
