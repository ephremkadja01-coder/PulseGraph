import networkx as nx
from pulsegraph.routing.realtime_tracker import (
    LIVE_TELEMETRY_STORE,
    compute_bearing_deg,
    heading_aware_map_match,
    ingest_gps_probe,
    get_live_telemetry_penalties,
    step_realtime_navigation,
)


def _build_dual_carriageway_city() -> nx.MultiDiGraph:
    G = nx.MultiDiGraph()
    # Boulevard Nord -> Sud (1 -> 2 -> 3) et voie parallele Est (1 -> 4 -> 3)
    G.add_node(1, x=-4.010, y=5.350)
    G.add_node(2, x=-4.010, y=5.335)
    G.add_node(3, x=-4.010, y=5.320)
    G.add_node(4, x=-3.995, y=5.335)

    G.add_edge(1, 2, name="Boulevard Principal", length=1600.0, travel_time=120.0, speed_kph=48.0)
    G.add_edge(2, 1, name="Boulevard Principal (Inverse)", length=1600.0, travel_time=120.0, speed_kph=48.0)
    G.add_edge(2, 3, name="Boulevard Principal", length=1600.0, travel_time=120.0, speed_kph=48.0)
    G.add_edge(1, 4, name="Voie Quartier", length=2200.0, travel_time=180.0, speed_kph=44.0)
    G.add_edge(4, 3, name="Voie Quartier", length=2200.0, travel_time=180.0, speed_kph=44.0)
    return G


def test_heading_aware_map_matching_avoids_opposite_lane():
    G = _build_dual_carriageway_city()
    south_bearing = compute_bearing_deg(5.350, -4.010, 5.335, -4.010)
    u, v = heading_aware_map_match(G, lat=5.342, lon=-4.010, heading_deg=south_bearing)
    assert (u, v) == (1, 2)


def test_realtime_reroute_on_live_congestion_probe():
    LIVE_TELEMETRY_STORE.clear()
    G = _build_dual_carriageway_city()

    # Une sonde signale un bouchon severe (4 km/h) devant sur le troncon (2 -> 3)
    ingest_gps_probe(G, lat=5.327, lon=-4.010, observed_speed_kmh=4.0, heading_deg=180.0)
    penalties = get_live_telemetry_penalties(G)
    assert (2, 3) in penalties and penalties[(2, 3)] > 5.0

    # Le conducteur est au noeud 1 et suivait [1, 2, 3] : le systeme le reroute par [1, 4, 3]
    res = step_realtime_navigation(
        G,
        current_lat=5.349,
        current_lon=-4.010,
        observed_speed_kmh=35.0,
        current_route_nodes=list((1, 2, 3)),
        target_node=3,
        heading_deg=180.0,
        min_gain_minutes=1.0,
    )
    assert res["rerouted"] is True
    assert 4 in res["active_path"] and res["active_path"][-1] == 3
    assert len(res["instructions"]) >= 2
    LIVE_TELEMETRY_STORE.clear()
