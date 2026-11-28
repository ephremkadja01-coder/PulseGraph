import json
import osmnx as ox
from pulsegraph.config import INTERIM_GRAPH_PATH, PROCESSED_DIR
from pulsegraph.routing.vrp_optimizer import optimize_multi_drop_delivery


def get_corridor_edges(G, road_keyword: str) -> set[tuple[int, int]]:
    """
    Bloque tous les troncons appartenant a un axe majeur donne (ex: Autoroute du Nord)
    pour simuler une fermeture realiste de corridor.
    """
    blocked = set()
    for u, v, data in G.edges(data=True):
        name = data.get("name", "")
        if isinstance(name, list):
            name = " ".join(name)
        if road_keyword.lower() in str(name).lower():
            blocked.add((int(u), int(v)))
    return blocked


def run_abidjan_resilience_benchmark():
    print("[1/3] Chargement du graphe d'Abidjan...")
    G = ox.load_graphml(INTERIM_GRAPH_PATH)

    # Tournee type Abidjan : Plateau (Pickup) -> Cocody, Marcory, Yopougon Est
    landmarks = [
        (5.3364, -4.0267),  # Plateau (Pickup)
        (5.3599, -4.0083),  # Cocody
        (5.3037, -3.9961),  # Marcory
        (5.3453, -4.0664),  # Yopougon Est
    ]
    nodes = [int(ox.distance.nearest_nodes(G, lon, lat)) for lat, lon in landmarks]
    pickup, *dropoffs = nodes

    # Prediction ST-GCN : fluidite a t0 (0.95) puis forte congestion a +15/+30 min (0.45 / 0.35)
    rush_hour_multipliers = {0: 0.95, 1: 0.45, 2: 0.35, 3: 0.60}

    print("[2/3] Duel : GPS Statique Classique vs PulseGraph IA (Heure de pointe)...")
    nominal_res = optimize_multi_drop_delivery(
        G, depot_node=pickup, dropoff_nodes=dropoffs, speed_multipliers=rush_hour_multipliers
    )

    # Simulation de fermeture complete du corridor 'Autoroute du Nord'
    blocked_corridor = get_corridor_edges(G, "Autoroute du Nord")
    print(f"[3/3] Simulation de coupure du corridor 'Autoroute du Nord' ({len(blocked_corridor)} troncons fermes)...")
    crisis_res = optimize_multi_drop_delivery(
        G,
        depot_node=pickup,
        dropoff_nodes=dropoffs,
        speed_multipliers=rush_hour_multipliers,
        blocked_edges=blocked_corridor,
    )

    benchmark_report = {
        "duel_gps_vs_pulsegraph": {
            "naive_gps_duration_min": nominal_res["naive_gps_duration_min"],
            "pulsegraph_duration_min": nominal_res["total_duration_min"],
            "time_saved_min": nominal_res["time_saved_min"],
            "improvement_pct": nominal_res["improvement_pct"],
            "naive_order": nominal_res["naive_stops"],
            "pulsegraph_order": nominal_res["ordered_stops"],
        },
        "crisis_rerouting": {
            "blocked_corridor": "Autoroute du Nord",
            "blocked_segments_count": len(blocked_corridor),
            "rerouted_duration_min": crisis_res["total_duration_min"],
            "rerouted_distance_km": crisis_res["total_distance_km"],
        },
    }

    out_path = PROCESSED_DIR / "resilience_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=2, ensure_ascii=False)

    print("\n=== RESULTATS DU BENCHMARK ABIDJAN (3 COLIS) ===")
    print(f"Temps GPS Statique Classique : {nominal_res['naive_gps_duration_min']} min")
    print(f"Temps PulseGraph IA          : {nominal_res['total_duration_min']} min")
    print(f"GAIN DE TEMPS REEL           : +{nominal_res['time_saved_min']} min economisees ({nominal_res['improvement_pct']}%)")
    print(f"Reroutage coupure Autoroute  : {crisis_res['total_duration_min']} min ({crisis_res['total_distance_km']} km)")
    return benchmark_report


if __name__ == "__main__":
    run_abidjan_resilience_benchmark()
