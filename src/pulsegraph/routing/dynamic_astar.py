import heapq
import math
import json
import networkx as nx
from pulsegraph.config import CENTRALITY_PATH


def haversine_seconds(lat1: float, lon1: float, lat2: float, lon2: float, max_speed_kmh: float = 90.0) -> float:
    """
    Heuristique admissible A* : temps minimal theorique a vol d'oiseau (en secondes).
    """
    r = 6371000.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    dist_m = 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return dist_m / (max_speed_kmh / 3.6)


def get_dynamic_edge_travel_time(
    edge_data: dict,
    arrival_offset_sec: float,
    speed_multipliers: dict[int, float] | None = None,
) -> float:
    """
    Calcule le temps de traversee dynamique (en secondes) d'une arete selon
    le creneau futur (tranches de 15 min) ou le livreur l'aborde.
    """
    base_tt = float(edge_data.get("travel_time", 10.0))
    if not speed_multipliers:
        return base_tt

    # Determination du palier temporel (0: 0-15min, 1: 15-30min, 2: 30-45min, 3: 45min+)
    slot = min(int(arrival_offset_sec // 900), max(speed_multipliers.keys()))
    factor = max(speed_multipliers.get(slot, 1.0), 0.15)  # Plancher de securite 15% vitesse libre
    return base_tt / factor


def time_dependent_astar(
    G: nx.MultiDiGraph,
    source: int,
    target: int,
    speed_multipliers: dict[int, float] | None = None,
    blocked_edges: set[tuple[int, int]] | None = None,
) -> dict:
    """
    Algorithme A* dependant du temps (Time-Dependent Shortest Path) sur le graphe d'Abidjan.
    Retourne le chemin, la duree totale (s), la distance (m) et le score de risque topologique.
    """
    blocked_edges = blocked_edges or set()
    target_lat = float(G.nodes[target]["y"])
    target_lon = float(G.nodes[target]["x"])

    # File de priorite : (f_score, g_score_sec, current_node)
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

            #Selection de la meilleure arête parallele (MultiDiGraph)
            best_edge_tt = float("inf")
            for _, edge_data in G[u][v].items():
                tt = get_dynamic_edge_travel_time(edge_data, current_time, speed_multipliers)
                if tt < best_edge_tt:
                    best_edge_tt = tt

            tentative_time = current_time + best_edge_tt
            if tentative_time < g_scores.get(v, float("inf")):
                g_scores[v] = tentative_time
                came_from[v] = u
                h = haversine_seconds(float(G.nodes[v]["y"]), float(G.nodes[v]["x"]), target_lat, target_lon)
                heapq.heappush(open_heap, (tentative_time + h, tentative_time, v))

    if target not in g_scores:
        return {"found": False, "path": [], "duration_sec": float("inf"), "distance_m": 0.0, "risk_score": 1.0}

    # Reconstruction du chemin et calcul des indicateurs
    path = [target]
    while path[-1] != source:
        path.append(came_from[path[-1]])
    path.reverse()

    total_dist = 0.0
    centrality_scores = {}
    if CENTRALITY_PATH.exists():
        with open(CENTRALITY_PATH, "r", encoding="utf-8") as f:
            centrality_scores = json.load(f).get("full_scores", {})

    edge_risks = []
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        total_dist += float(edge_data.get("length", 0.0))
        edge_risks.append(centrality_scores.get(f"{u}->{v}", 0.0))

    avg_risk = round(min(sum(edge_risks) / max(len(edge_risks), 1) * 10.0, 1.0), 3)

    return {
        "found": True,
        "path": path,
        "duration_sec": round(g_scores[target], 1),
        "duration_min": round(g_scores[target] / 60.0, 1),
        "distance_km": round(total_dist / 1000.0, 2),
        "risk_score": avg_risk,
    }
