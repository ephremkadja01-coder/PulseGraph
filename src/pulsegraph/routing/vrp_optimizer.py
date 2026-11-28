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


def _solve_tsp_order(depot: int, dropoffs: list[int], cache: dict) -> list[int]:
    if len(dropoffs) <= 6:
        best_seq = None
        best_cost = float("inf")
        for perm in itertools.permutations(dropoff_nodes := dropoffs):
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
) -> dict:
    elapsed_sec = 0.0
    total_dist_km = 0.0
    legs = []
    full_path = [next(iter(order))]

    for u, v in zip(order[:-1], order[1:]):
        shifted_mult = None
        if speed_multipliers:
            slot_shift = int(elapsed_sec // 900)
            shifted_mult = {max(0, k - slot_shift): val for k, val in speed_multipliers.items()}

        leg = time_dependent_astar(G, u, v, speed_multipliers=shifted_mult, blocked_edges=blocked_edges)
        if not leg["found"]:
            continue
        elapsed_sec += leg["duration_sec"]
        total_dist_km += leg["distance_km"]
        full_path.extend(leg["path"][1:])
        legs.append({
            "from_node": u,
            "to_node": v,
            "duration_min": leg["duration_min"],
            "distance_km": leg["distance_km"],
            "risk_score": leg["risk_score"],
            "path": leg["path"],
        })

    return {
        "total_duration_min": round(elapsed_sec / 60.0, 1),
        "total_distance_km": round(total_dist_km, 2),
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
    vehicle_type: str = "moto",
) -> dict:
    if speed_multipliers is None:
        speed_multipliers = predict_speed_multipliers_from_stgcn(departure_hour=departure_hour, weather=weather)

    reachable = [t for t in dropoff_nodes if time_dependent_astar(G, depot_node, t, blocked_edges=blocked_edges)["found"]]
    unreachable = [t for t in dropoff_nodes if t not in reachable]

    if not reachable:
        return {
            "ordered_stops": [depot_node], "unreachable_stops": unreachable, "naive_stops": [depot_node],
            "total_duration_min": 0.0, "naive_gps_duration_min": 0.0, "time_saved_min": 0.0,
            "improvement_pct": 0.0, "total_distance_km": 0.0, "full_path": [depot_node], "legs": [],
            "fuel_metrics": estimate_fuel_and_cost(0.0, 0.0, vehicle_type), "fuel_saved_fcfa": 0,
        }

    # 1. Evaluation du GPS Classique Statique
    naive_sequence = [depot_node] + reachable
    naive_real_min = 0.0
    naive_dist_km = 0.0
    for u, v in zip(naive_sequence[:-1], naive_sequence[1:]):
        static_leg = time_dependent_astar(G, u, v, speed_multipliers=None, blocked_edges=blocked_edges)
        if static_leg["found"]:
            naive_dist_km += static_leg["distance_km"]
            slot_shift = int((naive_real_min * 60.0) // 900)
            shifted_mult = {max(0, k - slot_shift): val for k, val in speed_multipliers.items()}
            naive_real_min += evaluate_fixed_path_under_real_traffic(G, static_leg["path"], shifted_mult)
    naive_real_min = round(naive_real_min, 1)

    # 2. Optimisation VRP PulseGraph
    all_points = [depot_node] + reachable
    cache = {
        (u, v): time_dependent_astar(G, u, v, speed_multipliers=speed_multipliers, blocked_edges=blocked_edges)
        for u in all_points for v in all_points if u != v
    }

    best_order = _solve_tsp_order(depot_node, reachable, cache)
    sim_res = _simulate_sequence(G, best_order, speed_multipliers, blocked_edges)
    pulse_min = sim_res["total_duration_min"]
    saved = round(max(naive_real_min - pulse_min, 0.0), 1)
    pct = round((saved / max(naive_real_min, 0.1)) * 100.0, 1)

    pg_fuel = estimate_fuel_and_cost(sim_res["total_distance_km"], pulse_min, vehicle_type)
    naive_fuel = estimate_fuel_and_cost(naive_dist_km, naive_real_min, vehicle_type)
    fuel_saved_fcfa = max(0, naive_fuel["fuel_cost_fcfa"] - pg_fuel["fuel_cost_fcfa"])

    return {
        "ordered_stops": best_order,
        "unreachable_stops": unreachable,
        "naive_stops": naive_sequence,
        "total_duration_min": pulse_min,
        "naive_gps_duration_min": naive_real_min,
        "time_saved_min": saved,
        "improvement_pct": pct,
        "total_distance_km": sim_res["total_distance_km"],
        "full_path": sim_res["full_path"],
        "legs": sim_res["legs"],
        "fuel_metrics": pg_fuel,
        "fuel_saved_fcfa": fuel_saved_fcfa,
        "context": {"departure_hour": departure_hour, "weather": weather, "speed_multipliers": speed_multipliers},
    }
