from datetime import datetime, timedelta, timezone

import networkx as nx

from pulsegraph.routing.vision_route_optimizer import PulseGraphRouter, RoadObservation
from pulsegraph.routing.spatial_index import nearest_directed_edge_fast


def _toy_graph() -> nx.MultiDiGraph:
    graph = nx.MultiDiGraph()
    graph.add_node(1, x=-4.010, y=5.320)
    graph.add_node(2, x=-4.010, y=5.340)
    graph.add_node(3, x=-3.990, y=5.320)
    graph.add_node(4, x=-3.990, y=5.340)
    graph.add_edge(1, 2, length=1000.0, travel_time=100.0, name="A")
    graph.add_edge(2, 4, length=1000.0, travel_time=100.0, name="A")
    graph.add_edge(1, 3, length=1500.0, travel_time=150.0, name="B")
    graph.add_edge(3, 4, length=1500.0, travel_time=150.0, name="B")
    return graph


def _observation(now: datetime, class_name="pothole_damage", **overrides) -> dict:
    value = {
        "observation_id": "vision-1",
        "captured_at": now.isoformat(),
        "lat": 5.340,
        "lon": -4.000,
        "heading_deg": 90.0,
        "class_name": class_name,
        "confidence": 0.95,
        "confirmed": False,
    }
    value.update(overrides)
    return value


def test_edge_map_match_handles_position_between_nodes():
    edge, distance_m = nearest_directed_edge_fast(
        _toy_graph(), 5.340, -4.000, heading_deg=90.0
    )
    assert edge == (2, 4)
    assert distance_m < 1.0


def test_detection_adapter_requires_a_road_event_class():
    now = datetime.now(timezone.utc)
    observation = RoadObservation.from_detection(
        {"class": "pothole", "confidence": 0.82, "bbox": [10, 20, 60, 70]},
        observation_id="frame-7-box-1",
        captured_at=now,
        projected_lat=5.340,
        projected_lon=-4.000,
        heading_deg=90.0,
    )
    assert observation.class_name == "pothole_damage"
    assert observation.confidence == 0.82

    try:
        RoadObservation.from_detection(
            {"class": "car", "confidence": 0.9},
            observation_id="frame-7-car-1",
            captured_at=now,
            projected_lat=5.340,
            projected_lon=-4.000,
        )
    except ValueError as exc:
        assert "ne représente pas un événement routier" in str(exc)
    else:
        raise AssertionError("Un objet COCO générique ne doit pas devenir un hazard routier.")


def test_confirmed_blockage_changes_route_but_pothole_is_soft_penalty():
    now = datetime.now(timezone.utc)
    router = PulseGraphRouter(_toy_graph(), observation_half_life_sec=900.0)
    request = {
        "origin": (5.320, -4.010),
        "destination": (5.340, -3.990),
        "speed_multipliers": {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
        "now": now,
    }

    pothole = router.plan_routes(
        **request,
        observations=[_observation(now)],
    )
    assert pothole["found"] is True
    assert pothole["routes"][0]["path"] == [1, 2, 4]
    edge_effect = pothole["observation_fusion"]["edge_effects"][0]
    assert edge_effect["penalty_multiplier"] < 1.03
    assert edge_effect["blocked"] is False

    blocked = router.plan_routes(
        **request,
        observations=[
            _observation(
                now,
                "blocked",
                observation_id="confirmed-closure",
                confidence=1.0,
                confirmed=True,
            )
        ],
    )
    assert blocked["found"] is True
    assert blocked["routes"][0]["path"] == [1, 3, 4]
    assert blocked["observation_fusion"]["vision_confirmed_blocked_edges"] == [[2, 4]]


def test_stale_observation_is_reported_and_does_not_affect_route():
    now = datetime.now(timezone.utc)
    router = PulseGraphRouter(_toy_graph(), observation_half_life_sec=60.0)
    result = router.plan_routes(
        (5.320, -4.010),
        (5.340, -3.990),
        observations=[_observation(now - timedelta(minutes=10))],
        speed_multipliers={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
        now=now,
    )
    assert result["routes"][0]["path"] == [1, 2, 4]
    assert result["observation_fusion"]["matched_count"] == 0
    assert result["observation_fusion"]["ignored"][0]["reason"] == "expired"
