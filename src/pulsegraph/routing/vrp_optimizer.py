import itertools
import networkx as nx
from pulsegraph.routing.dynamic_astar import time_dependent_astar


def optimize_multi_drop_delivery(
    G: nx.MultiDiGraph,
    depot_node: int,
    dropoff_nodes: list[int],
    speed_multipliers: dict[int, float] | None = None,
    blocked_edges: set[tuple[int, int]] | None = None,
) -> dict:
    """
    Resout le probleme d'ordonnancement de tournee multi-colis (VRP)
    en tenant compte des temps de trajet dynamiques predits par PulseSTGCN.
    """
    if not dropoff_nodes:
        return {"ordered_stops": [depot_node], "total_duration_min": 0.0, "total_distance_km": 0.0, "legs": []}

    # Calcul de la matrice des temps de parcours initiaux entre tous les points d'interet
    all_points = [depot_node] + dropoff_nodes
    pairwise_cache = {}
    for u in all_points:
        for v in all_points:
            if u != v:
                pairwise_cache[(u, v)] = time_dependent_astar(
                    G, u, v, speed_multipliers=speed_multipliers, blocked_edges=blocked_edges
                )

    # Recherche de la permutation optimale (exacte jusqu'a 6 colis, glouton au-dela)
    best_order = None
    best_est_time = float("inf")

    if len(dropoff_nodes) <= 6:
        for perm in itertools.permutations(dropoff_nodes):
            seq = [depot_node] + list(perm)
            est = sum(pairwise_cache[(seq[i], seq[i + 1])]["duration_sec"] for i in range(len(seq) - 1))
            if est < best_est_time:
                best_est_time = est
                best_order = seq
    else:
        unvisited = set(dropoff_nodes)
        curr = depot_node
        best_order = [curr]
        while unvisited:
            nxt = min(unvisited, key=lambda node: pairwise_cache[(curr, node)]["duration_sec"])
            best_order.append(nxt)
            unvisited.remove(nxt)
            curr = nxt

    # Re-evaluation sequentielle stricte avec accumulation des decalages horaires (Dynamic A*)
    elapsed_sec = 0.0
    total_dist_km = 0.0
    legs = []
    full_node_path = [depot_node]

    for i in range(len(best_order) - 1):
        u, v = best_order[i], best_order[i + 1]
        # Ajustement des multiplicateurs en fonction du temps deja ecoule dans la tournee
        shifted_multipliers = None
        if speed_multipliers:
            slot_shift = int(elapsed_sec // 900)
            shifted_multipliers = {
                max(0, k - slot_shift): val for k, val in speed_multipliers.items()
            }

        leg_res = time_dependent_astar(
            G, u, v, speed_multipliers=shifted_multipliers, blocked_edges=blocked_edges
        )
        elapsed_sec += leg_res["duration_sec"]
        total_dist_km += leg_res["distance_km"]
        full_node_path.extend(leg_res["path"][1:])
        legs.append({
            "from_node": u,
            "to_node": v,
            "duration_min": leg_res["duration_min"],
            "distance_km": leg_res["distance_km"],
            "risk_score": leg_res["risk_score"],
            "path": leg_res["path"],
        })

    return {
        "ordered_stops": best_order,
        "total_duration_min": round(elapsed_sec / 60.0, 1),
        "total_distance_km": round(total_dist_km, 2),
        "full_path": full_node_path,
        "legs": legs,
    }
