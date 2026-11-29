import itertools
import networkx as nx
from pulsegraph.routing.dynamic_astar import (
    time_dependent_astar,
    evaluate_fixed_path_under_real_traffic,
)
from pulsegraph.routing.context_engine import (
    predict_speed_multipliers_from_stgcn,
    estimate_fuel_and_cost,
)


def compute_toll_cost_fcfa(G: nx.MultiDiGraph, path: list[int], vehicle_type: str = "car") -> tuple[int, list[str]]:
    if vehicle_type == "moto" or len(path) < 2:
        return 0, []

    tolls_crossed = set()
    for u, v in zip(path[:-1], path[1:]):
        if not G.has_edge(u, v):
            continue
        for _, data in G[u][v].items():
            name = str(data.get("name", "")).lower()
            if "pont henri konan bédié" in name:
                tolls_crossed.add("Pont HKB (1 000 FCFA)")
            elif "4ᵉ pont" in name:
                tolls_crossed.add("4ᵉ Pont (500 FCFA)")

    total_fcfa = 0
    for t in tolls_crossed:
        if "HKB" in t:
            total_fcfa += 1000
        elif "4ᵉ Pont" in t:
            total_fcfa += 500
    return total_fcfa, sorted(list(tolls_crossed))


def _solve_tsp_order(depot: int, dropoffs: list[int], cache: dict) -> list[int]:
    if len(dropoffs) <= 6:
        best_seq = None
        best_cost = float("inf")
        for perm in itertools.permutations(dropoffs):
            seq = [depot] + list(perm)
            cost = sum(cache[(u, v)]["duration_sec"] for u, v in zip(seq[:-1], seq[1:]))
            if cost < best_cost:
                best_cost = cost
                best_seq = seq
        return best_seq

    unvisited = set(dropoffs)
    curr = depot
    seq = [curr]
    while unvisited:
        nxt = min(unvisited, key=lambda node: cache[(curr, node)]["duration_sec"])
        seq.append(nxt)
        unvisited.remove(nxt)
        curr = nxt
    return seq


def _simulate_sequence(
    G: nx.MultiDiGraph,
    order: list[int],
    speed_multipliers: dict[int, float] | None,
    blocked_edges: set[tuple[int, int]] | None,
    risk_aversion: float = 0.25,
    service_time_min: float = 0.0,
    avoid_tolls: bool = False,
    avoid_bad_roads: bool = False,
    weather: str = "clear",
    vehicle_type: str = "car",
    hazard_penalties: dict[tuple[int, int], float] | None = None,
) -> dict:
    elapsed_sec = 0.0
    total_dist_km = 0.0
    total_rough_km = 0.0
    legs = []
    full_path = [next(iter(order))]

    for idx, (u, v) in enumerate(zip(order[:-1], order[1:])):
        shifted_mult = None
        if speed_multipliers:
            slot_shift = int(elapsed_sec // 900)
            shifted_mult = {max(0, k - slot_shift): val for k, val in speed_multipliers.items()}

        leg = time_dependent_astar(
            G,
            u,
            v,
            speed_multipliers=shifted_mult,
            blocked_edges=blocked_edges,
            risk_aversion=risk_aversion,
            avoid_tolls=avoid_tolls,
            avoid_bad_roads=avoid_bad_roads,
            weather=weather,
            vehicle_type=vehicle_type,
            hazard_penalties=hazard_penalties,
        )
        if not leg["found"]:
            continue
        elapsed_sec += leg["duration_sec"]
        if idx < len(order) - 2 and service_time_min > 0:
            elapsed_sec += service_time_min * 60.0

        total_dist_km += leg["distance_km"]
        total_rough_km += leg.get("rough_road_km", 0.0)
        full_path.extend(leg["path"][1:])
        legs.append({
            "from_node": u,
            "to_node": v,
            "duration_min": leg["duration_min"],
            "distance_km": leg["distance_km"],
            "rough_road_km": leg.get("rough_road_km", 0.0),
            "risk_score": leg["risk_score"],
            "path": leg["path"],
        })

    avg_risk = round(sum(l["risk_score"] for l in legs) / max(len(legs), 1), 3)
    duration_min = round(elapsed_sec / 60.0, 1)
    margin = round(max(1.5, duration_min * (0.06 + 0.14 * avg_risk)), 1)

    return {
        "total_duration_min": duration_min,
        "eta_window_min": list((round(max(1.0, duration_min - margin * 0.4), 1), round(duration_min + margin, 1))),
        "total_distance_km": round(total_dist_km, 2),
        "rough_road_km": round(total_rough_km, 2),
        "avg_risk_score": avg_risk,
        "full_path": full_path,
        "legs": legs,
    }


def optimize_multi_drop_delivery(
    G: nx.MultiDiGraph,
    depot_node: int,
    dropoff_nodes: list[int],
    speed_multipliers: dict[int, float] | None = None,
    blocked_edges: set[tuple[int, int]] | None = None,
    departure_hour: int = 17,
    weather: str = "clear",
    vehicle_type: str = "car",
    service_time_min: float = 0.0,
    avoid_tolls: bool = False,
    avoid_bad_roads: bool = False,
    hazard_penalties: dict[tuple[int, int], float] | None = None,
) -> dict:
    if speed_multipliers is None:
        speed_multipliers = predict_speed_multipliers_from_stgcn(departure_hour=departure_hour, weather=weather)

    reachable = [
        t
        for t in dropoff_nodes
        if time_dependent_astar(
            G, depot_node, t, blocked_edges=blocked_edges, avoid_tolls=avoid_tolls,
            avoid_bad_roads=avoid_bad_roads, weather=weather, vehicle_type=vehicle_type,
            hazard_penalties=hazard_penalties
        )["found"]
    ]
    unreachable = [t for t in dropoff_nodes if t not in reachable]

    if not reachable:
        return {
            "mode": "empty", "ordered_stops": [depot_node], "unreachable_stops": unreachable,
            "total_duration_min": 0.0, "naive_gps_duration_min": 0.0, "time_saved_min": 0.0,
            "improvement_pct": 0.0, "total_distance_km": 0.0, "rough_road_km": 0.0,
            "full_path": [depot_node], "legs": [],
            "fuel_metrics": estimate_fuel_and_cost(0.0, 0.0, vehicle_type), "fuel_saved_fcfa": 0,
            "toll_cost_fcfa": 0, "tolls_crossed": [],
        }

    naive_sequence = [depot_node] + reachable
    naive_real_min = 0.0
    naive_dist_km = 0.0
    for idx, (u, v) in enumerate(zip(naive_sequence[:-1], naive_sequence[1:])):
        static_leg = time_dependent_astar(
            G, u, v, speed_multipliers=None, blocked_edges=blocked_edges, risk_aversion=0.0, avoid_tolls=avoid_tolls
        )
        if static_leg["found"]:
            naive_dist_km += static_leg["distance_km"]
            slot_shift = int((naive_real_min * 60.0) // 900)
            shifted_mult = {max(0, k - slot_shift): val for k, val in speed_multipliers.items()}
            naive_real_min += evaluate_fixed_path_under_real_traffic(
                G, static_leg["path"], shifted_mult, weather=weather,
                vehicle_type=vehicle_type, hazard_penalties=hazard_penalties
            )
            if idx < len(naive_sequence) - 2 and service_time_min > 0:
                naive_real_min += service_time_min
    naive_real_min = round(naive_real_min, 1)

    all_points = [depot_node] + reachable
    cache = {
        (u, v): time_dependent_astar(
            G, u, v, speed_multipliers=speed_multipliers, blocked_edges=blocked_edges,
            risk_aversion=0.25, avoid_tolls=avoid_tolls, avoid_bad_roads=avoid_bad_roads,
            weather=weather, vehicle_type=vehicle_type, hazard_penalties=hazard_penalties
        )
        for u in all_points for v in all_points if u != v
    }
    best_order = _solve_tsp_order(depot_node, reachable, cache)

    sim_optimal = _simulate_sequence(
        G, best_order, speed_multipliers, blocked_edges, risk_aversion=0.25,
        service_time_min=service_time_min, avoid_tolls=avoid_tolls, avoid_bad_roads=avoid_bad_roads,
        weather=weather, vehicle_type=vehicle_type, hazard_penalties=hazard_penalties
    )
    sim_safe = _simulate_sequence(
        G, best_order, speed_multipliers, blocked_edges, risk_aversion=0.75,
        service_time_min=service_time_min, avoid_tolls=avoid_tolls, avoid_bad_roads=True,
        weather=weather, vehicle_type=vehicle_type, hazard_penalties=hazard_penalties
    )

    pulse_min = sim_optimal["total_duration_min"]
    saved = round(max(naive_real_min - pulse_min, 0.0), 1)
    pct = round((saved / max(naive_real_min, 0.1)) * 100.0, 1)

    pg_fuel = estimate_fuel_and_cost(sim_optimal["total_distance_km"], pulse_min, vehicle_type)
    naive_fuel = estimate_fuel_and_cost(naive_dist_km, naive_real_min, vehicle_type)
    fuel_saved_fcfa = max(0, naive_fuel["fuel_cost_fcfa"] - pg_fuel["fuel_cost_fcfa"])
    toll_cost_fcfa, tolls_crossed = compute_toll_cost_fcfa(G, sim_optimal["full_path"], vehicle_type)

    later_hour = (departure_hour + 1) % 24
    later_mult = predict_speed_multipliers_from_stgcn(departure_hour=later_hour, weather=weather)
    sim_later = _simulate_sequence(
        G, best_order, later_mult, blocked_edges, risk_aversion=0.25,
        service_time_min=service_time_min, avoid_tolls=avoid_tolls, avoid_bad_roads=avoid_bad_roads,
        weather=weather, vehicle_type=vehicle_type, hazard_penalties=hazard_penalties
    )
    later_diff = round(pulse_min - sim_later["total_duration_min"], 1)

    advisor_msg = (
        f"Partir à {later_hour}h00 ferait gagner {later_diff} min supplémentaires."
        if later_diff >= 3.0
        else f"Départ à {departure_hour}h00 recommandé (meilleur créneau proche)."
    )

    return {
        "mode": "point_to_point" if len(reachable) == 1 else "multi_stop_vrp",
        "ordered_stops": best_order,
        "unreachable_stops": unreachable,
        "naive_stops": naive_sequence,
        "total_duration_min": pulse_min,
        "eta_window_min": sim_optimal["eta_window_min"],
        "naive_gps_duration_min": naive_real_min,
        "time_saved_min": saved,
        "improvement_pct": pct,
        "total_distance_km": sim_optimal["total_distance_km"],
        "rough_road_km": sim_optimal["rough_road_km"],
        "avg_risk_score": sim_optimal["avg_risk_score"],
        "full_path": sim_optimal["full_path"],
        "safe_bypass_option": {
            "duration_min": sim_safe["total_duration_min"],
            "distance_km": sim_safe["total_distance_km"],
            "rough_road_km": sim_safe["rough_road_km"],
            "risk_score": sim_safe["avg_risk_score"],
            "full_path": sim_safe["full_path"],
        },
        "departure_advisor": {
            "current_hour": departure_hour,
            "next_hour": later_hour,
            "next_hour_duration_min": sim_later["total_duration_min"],
            "recommendation": advisor_msg,
        },
        "legs": sim_optimal["legs"],
        "fuel_metrics": pg_fuel,
        "fuel_saved_fcfa": fuel_saved_fcfa,
        "toll_cost_fcfa": toll_cost_fcfa,
        "tolls_crossed": tolls_crossed,
    }
