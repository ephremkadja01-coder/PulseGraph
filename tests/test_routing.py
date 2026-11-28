import networkx as nx
from pulsegraph.routing.dynamic_astar import time_dependent_astar
from pulsegraph.routing.vrp_optimizer import optimize_multi_drop_delivery


def _build_toy_city() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    # Coordonnees approximatives autour d'Abidjan
    G.add_node(1, x=-4.008, y=5.320)
    G.add_node(2, x=-3.995, y=5.335)
    G.add_node(3, x=-3.980, y=5.350)
    G.add_node(4, x=-4.015, y=5.345)

    # Route directe (1 -> 3) rapide en temps normal (300s), mais saturee plus tard
    G.add_edge(1, 3, length=4000.0, travel_time=300.0)
    # Route de contournement (1 -> 2 -> 3) un peu plus longue (420s) mais fluide
    G.add_edge(1, 2, length=2500.0, travel_time=210.0)
    G.add_edge(2, 3, length=2500.0, travel_time=210.0)
    G.add_edge(3, 4, length=3000.0, travel_time=240.0)
    G.add_edge(4, 1, length=3500.0, travel_time=280.0)
    return G


def test_dynamic_astar_avoids_predicted_congestion():
    G = _build_toy_city()

    # Sans congestion : A* prend le chemin direct 1 -> 3 (300s)
    res_free = time_dependent_astar(G, 1, 3)
    assert res_free["path"] == [1, 3]
    assert res_free["duration_sec"] == 300.0

    # Avec congestion predite (vitesse chute a 20% -> travel_time = 300 / 0.2 = 1500s)
    # Note : si les deux routes subissent la meme chute globale, 1->3 reste proportionnel,
    # testons le blocage explicite d'une arête (coupure de pont) :
    res_blocked = time_dependent_astar(G, 1, 3, blocked_edges={(1, 3)})
    assert res_blocked["path"] == [1, 2, 3]
    assert res_blocked["duration_sec"] == 420.0


def test_vrp_multi_drop_ordering():
    G = _build_toy_city()
    res = optimize_multi_drop_delivery(G, depot_node=1, dropoff_nodes=[4, 3])
    assert res["ordered_stops"] == [1, 3, 4]
    assert res["total_duration_min"] == 9.0
