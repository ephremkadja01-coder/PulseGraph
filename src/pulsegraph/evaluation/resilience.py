import json
import osmnx as ox
from pulsegraph.config import INTERIM_GRAPH_PATH, PROCESSED_DIR
from pulsegraph.routing.vrp_optimizer import optimize_multi_drop_delivery
from pulsegraph.routing.context_engine import ABIDJAN_LANDMARKS


def get_corridor_edges(G, road_keyword: str) -> set[tuple[int, int]]:
    blocked = set()
    for u, v, data in G.edges(data=True):
        name = data.get("name", "")
        if isinstance(name, list):
            name = " ".join(name)
        if road_keyword.lower() in str(name).lower():
            blocked.add((int(u), int(v)))
    return blocked


def run_abidjan_resilience_benchmark():
    print("[1/3] Chargement du graphe elargi d'Abidjan (2036 noeuds)...")
    G = ox.load_graphml(INTERIM_GRAPH_PATH)

    keys = ["plateau_centre", "cocody_riviera2", "marcory_zone4", "yopougon_siporex"]
    nodes = [
        int(ox.distance.nearest_nodes(G, ABIDJAN_LANDMARKS[k]["lon"], ABIDJAN_LANDMARKS[k]["lat"]))
        for k in keys
    ]
    pickup, *dropoffs = nodes

    print("[2/3] Duel : GPS Statique vs PulseGraph IA (18h00 + Forte Pluie + Moto 125cc)...")
    rain_res = optimize_multi_drop_delivery(
        G,
        depot_node=pickup,
        dropoff_nodes=dropoffs,
        departure_hour=18,
        weather="heavy_rain",
        vehicle_type="moto",
    )

    blocked_4e_pont = get_corridor_edges(G, "4ᵉ pont")
    print(f"[3/3] Simulation de coupure du '4e Pont' ({len(blocked_4e_pont)} troncons fermes)...")
    crisis_res = optimize_multi_drop_delivery(
        G,
        depot_node=pickup,
        dropoff_nodes=dropoffs,
        departure_hour=18,
        weather="heavy_rain",
        vehicle_type="moto",
        blocked_edges=blocked_4e_pont,
    )

    report = {
        "rain_rush_hour_duel": {
            "naive_gps_duration_min": rain_res["naive_gps_duration_min"],
            "pulsegraph_duration_min": rain_res["total_duration_min"],
            "time_saved_min": rain_res["time_saved_min"],
            "improvement_pct": rain_res["improvement_pct"],
            "fuel_cost_fcfa": rain_res["fuel_metrics"]["fuel_cost_fcfa"],
            "fuel_saved_fcfa": rain_res["fuel_saved_fcfa"],
        },
        "bridge_outage_rerouting": {
            "blocked_bridge": "4e Pont (Pont Alassane Ouattara)",
            "rerouted_duration_min": crisis_res["total_duration_min"],
            "rerouted_distance_km": crisis_res["total_distance_km"],
        },
    }

    with open(PROCESSED_DIR / "resilience_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n=== BENCHMARK COMPLET ABIDJAN (18H00 + FORTE PLUIE) ===")
    print(f"Temps GPS Classique        : {rain_res['naive_gps_duration_min']} min")
    print(f"Temps PulseGraph IA        : {rain_res['total_duration_min']} min")
    print(f"GAIN DE TEMPS              : +{rain_res['time_saved_min']} min ({rain_res['improvement_pct']}%)")
    print(f"Cout Carburant (Super 905F): {rain_res['fuel_metrics']['fuel_cost_fcfa']} FCFA (Economie : +{rain_res['fuel_saved_fcfa']} FCFA)")
    print(f"Reroutage coupure 4e Pont  : {crisis_res['total_duration_min']} min ({crisis_res['total_distance_km']} km)")
    return report


if __name__ == "__main__":
    run_abidjan_resilience_benchmark()
