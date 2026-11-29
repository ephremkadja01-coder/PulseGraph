import networkx as nx
from pulsegraph.routing.dynamic_astar import time_dependent_astar
from pulsegraph.routing.vrp_optimizer import optimize_multi_drop_delivery


def _build_toy_city() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    G.add_node(1, x=-4.008, y=5.320)
    G.add_node(2, x=-3.995, y=5.335)
    G.add_node(3, x=-3.980, y=5.350)
    G.add_node(4, x=-4.015, y=5.345)

    G.add_edge(1, 3, length=4000.0, travel_time=300.0)
    G.add_edge(1, 2, length=2500.0, travel_time=210.0)
    G.add_edge(2, 3, length=2500.0, travel_time=210.0)
    G.add_edge(3, 4, length=3000.0, travel_time=240.0)
    G.add_edge(4, 1, length=3500.0, travel_time=280.0)
    return G


def test_dynamic_astar_avoids_predicted_congestion():
    G = _build_toy_city()
    res_free = time_dependent_astar(G, 1, 3)
    assert res_free["path"] == list((1, 3))
    assert res_free["duration_sec"] == 303.5  # 300s + 3.5s traversee carrefour

    res_blocked = time_dependent_astar(G, 1, 3, blocked_edges={(1, 3)})
    assert res_blocked["path"] == list((1, 2, 3))
    assert res_blocked["duration_sec"] == 423.5


def test_vrp_multi_drop_and_citizen_modes():
    G = _build_toy_city()
    free_flow = {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0}

    # 1. Mode Citoyen (point-a-point avec alternative anti-bouchon et fourchette ETA)
    citizen_res = optimize_multi_drop_delivery(G, depot_node=1, dropoff_nodes=list((3,)), speed_multipliers=free_flow)
    assert citizen_res["mode"] == "point_to_point"
    assert len(citizen_res["eta_window_min"]) == 2
    assert "safe_bypass_option" in citizen_res

    # 2. Mode Multi-Arrets / Livraison
    vrp_res = optimize_multi_drop_delivery(
        G, depot_node=1, dropoff_nodes=list((4, 3)), departure_hour=18, weather="heavy_rain", vehicle_type="moto"
    )
    assert vrp_res["mode"] == "multi_stop_vrp"
    assert vrp_res["ordered_stops"] == list((1, 3, 4))
    assert vrp_res["fuel_metrics"]["fuel_cost_fcfa"] > 0
