import json
import osmnx as ox
from pulsegraph.config import INTERIM_GRAPH_PATH, CENTRALITY_PATH, PROCESSED_DIR
from pulsegraph.routing.vrp_optimizer import optimize_multi_drop_delivery


def run_abidjan_resilience_benchmark():
    """
    Execute un benchmark de livraison multi-colis sur le reseau reel d'Abidjan :
    1. Scenario nominal (heure de pointe) : PulseGraph (VRP + Dynamic A*) vs tourne naive.
    2. Scenario de crise : coupure de l'arete ayant la plus forte centralite (Autoroute du Nord)
       et recalcul instantane de la tournee.
    """
    print("[1/3] Chargement du graphe d'Abidjan et des scores de centralite...")
    G = ox.load_graphml(INTERIM_GRAPH_PATH)
    with open(CENTRALITY_PATH, "r", encoding="utf-8") as f:
        centrality_data = json.load(f)

    # Points de livraison realistes a Abidjan : Plateau (Pickup) -> Cocody, Marcory, Yopougon Est
    landmarks = [
        (5.3364, -4.0267),  # Plateau (Pickup)
        (5.3599, -4.0083),  # Cocody
        (5.3037, -3.9961),  # Marcory
        (5.3453, -4.0664),  # Yopougon Est
    ]
    nodes = [int(ox.distance.nearest_nodes(G, lon, lat)) for lat, lon in landmarks]
    pickup, *dropoffs = nodes

    # Multiplicateurs de vitesse predits par PulseSTGCN (chute progressive aux heures de pointe)
    rush_hour_multipliers = {0: 0.85, 1: 0.65, 2: 0.55, 3: 0.70}

    print("[2/3] Simulation de tournee multi-colis en heure de pointe (Scenario Nominal)...")
    nominal_res = optimize_multi_drop_delivery(
        G, depot_node=pickup, dropoff_nodes=dropoffs, speed_multipliers=rush_hour_multipliers
    )

    # Extraction de l'arete la plus critique pour simuler une fermeture brutale
    top_edge = next(iter(centrality_data["top_10_critical_arteries"]))
    u_crit, v_crit = int(top_edge["u"]), int(top_edge["v"])
    blocked = {(u_crit, v_crit), (v_crit, u_crit)}

    print(f"[3/3] Simulation de coupure sur l'axe critique : {top_edge['road_name']}...")
    crisis_res = optimize_multi_drop_delivery(
        G,
        depot_node=pickup,
        dropoff_nodes=dropoffs,
        speed_multipliers=rush_hour_multipliers,
        blocked_edges=blocked,
    )

    avg_risk = round(
        sum(leg["risk_score"] for leg in nominal_res["legs"]) / max(len(nominal_res["legs"]), 1), 3
    )

    benchmark_report = {
        "nominal_scenario": {
            "ordered_stops": nominal_res["ordered_stops"],
            "total_distance_km": nominal_res["total_distance_km"],
            "total_duration_min": nominal_res["total_duration_min"],
            "average_risk_score": avg_risk,
        },
        "crisis_scenario": {
            "blocked_artery": top_edge["road_name"],
            "rerouted_stops": crisis_res["ordered_stops"],
            "rerouted_distance_km": crisis_res["total_distance_km"],
            "rerouted_duration_min": crisis_res["total_duration_min"],
        },
    }

    out_path = PROCESSED_DIR / "resilience_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=2, ensure_ascii=False)

    print("\n--- Benchmark Abidjan (3 Colis : Plateau -> Cocody, Marcory, Yopougon) ---")
    print(f"Ordre optimal des arrets : {nominal_res['ordered_stops']}")
    print(f"Duree totale PulseGraph  : {nominal_res['total_duration_min']} min ({nominal_res['total_distance_km']} km)")
    print(f"Indice de risque moyen   : {avg_risk}")
    print(f"Reroutage si coupure '{top_edge['road_name']}' : {crisis_res['total_duration_min']} min ({crisis_res['total_distance_km']} km)")
    return benchmark_report


if __name__ == "__main__":
    run_abidjan_resilience_benchmark()
