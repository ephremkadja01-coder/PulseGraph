import math
import time
import networkx as nx
import osmnx as ox
from pulsegraph.routing.dynamic_astar import time_dependent_astar, haversine_seconds
from pulsegraph.routing.context_engine import predict_speed_multipliers_from_stgcn

LIVE_TELEMETRY_STORE: dict[tuple[int, int], dict] = {}


def compute_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def angular_diff_deg(b1: float, b2: float) -> float:
    diff = abs(b1 - b2) % 360.0
    return 360.0 - diff if diff > 180.0 else diff


def heading_aware_map_match(
    G: nx.MultiDiGraph,
    lat: float,
    lon: float,
    heading_deg: float | None = None,
) -> tuple[int, int]:
    if heading_deg is None:
        u, v, _ = ox.distance.nearest_edges(G, lon, lat)
        return int(u), int(v)

    center_node = int(min(G.nodes, key=lambda n: haversine_seconds(lat, lon, float(G.nodes[n]["y"]), float(G.nodes[n]["x"]))))
    candidate_nodes = {center_node}
    for nbr in list(G.predecessors(center_node)) + list(G.successors(center_node)):
        candidate_nodes.add(int(nbr))

    best_edge = None
    best_score = float("inf")

    for u in candidate_nodes:
        u_lat, u_lon = float(G.nodes[u]["y"]), float(G.nodes[u]["x"])
        for v in G.successors(u):
            v_lat, v_lon = float(G.nodes[v]["y"]), float(G.nodes[v]["x"])
            mid_lat, mid_lon = 0.5 * (u_lat + v_lat), 0.5 * (u_lon + v_lon)
            dist_sec = haversine_seconds(lat, lon, mid_lat, mid_lon, max_speed_kmh=36.0)

            edge_bearing = compute_bearing_deg(u_lat, u_lon, v_lat, v_lon)
            angle_err = angular_diff_deg(heading_deg, edge_bearing)

            heading_penalty = 0.0 if angle_err < 45.0 else (angle_err * 0.15 if angle_err < 105.0 else 500.0)
            score = dist_sec + heading_penalty
            if score < best_score:
                best_score = score
                best_edge = (int(u), int(v))

    if best_edge is not None:
        return best_edge
    u, v, _ = ox.distance.nearest_edges(G, lon, lat)
    return int(u), int(v)


def ingest_gps_probe(
    G: nx.MultiDiGraph,
    lat: float,
    lon: float,
    observed_speed_kmh: float,
    heading_deg: float | None = None,
) -> tuple[int, int]:
    u, v = heading_aware_map_match(G, lat, lon, heading_deg=heading_deg)
    now = time.time()
    speed = max(2.0, float(observed_speed_kmh))

    LIVE_TELEMETRY_STORE[(u, v)] = {"speed_kmh": speed, "ts": now}

    if speed < 15.0:
        for p1 in G.predecessors(u):
            p1 = int(p1)
            if (p1, u) not in LIVE_TELEMETRY_STORE:
                LIVE_TELEMETRY_STORE[(p1, u)] = {"speed_kmh": max(4.0, speed * 1.35), "ts": now}
            for p2 in G.predecessors(p1):
                p2 = int(p2)
                if (p2, p1) not in LIVE_TELEMETRY_STORE:
                    LIVE_TELEMETRY_STORE[(p2, p1)] = {"speed_kmh": max(8.0, speed * 1.75), "ts": now}

    return u, v


def get_live_telemetry_penalties(G: nx.MultiDiGraph, half_life_sec: float = 420.0) -> dict[tuple[int, int], float]:
    now = time.time()
    penalties: dict[tuple[int, int], float] = {}
    expired = []

    for edge, info in LIVE_TELEMETRY_STORE.items():
        age = now - info["ts"]
        if age > half_life_sec * 3.0:
            expired.append(edge)
            continue

        u, v = edge
        if G.has_edge(u, v):
            edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
            free_speed_kmh = float(edge_data.get("speed_kph", 40.0))
            obs_speed = info["speed_kmh"]
            if obs_speed < free_speed_kmh * 0.85:
                raw_ratio = min(free_speed_kmh / max(obs_speed, 2.0), 12.0)
                decay = math.exp(-age / half_life_sec)
                effective_mult = 1.0 + (raw_ratio - 1.0) * decay
                if effective_mult > 1.08:
                    penalties[edge] = round(effective_mult, 2)

    for edge in expired:
        del LIVE_TELEMETRY_STORE[edge]

    return penalties


def build_turn_by_turn_instructions(G: nx.MultiDiGraph, path: list[int]) -> list[dict]:
    if len(path) < 2:
        return []

    instructions = []
    prev_bearing = None
    acc_dist_m = 0.0
    curr_road = "Voie urbaine"

    for i, (u, v) in enumerate(zip(path[:-1], path[1:])):
        edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        seg_len = float(edge_data.get("length", 0.0))
        raw_name = edge_data.get("name", "")
        if isinstance(raw_name, list):
            raw_name = " / ".join(raw_name)
        road_name = str(raw_name).strip() if raw_name else "Voie de liaison"

        bearing = compute_bearing_deg(
            float(G.nodes[u]["y"]), float(G.nodes[u]["x"]),
            float(G.nodes[v]["y"]), float(G.nodes[v]["x"]),
        )

        if i == 0:
            curr_road = road_name
            acc_dist_m = seg_len
            prev_bearing = bearing
            continue

        diff = (bearing - prev_bearing + 540.0) % 360.0 - 180.0
        turn_type = None
        if diff > 38.0:
            turn_type = "Tourner à droite"
        elif diff < -38.0:
            turn_type = "Tourner à gauche"
        elif road_name != curr_road and road_name != "Voie de liaison":
            turn_type = "Continuer"

        if turn_type:
            instructions.append({
                "action": "Départ" if not instructions else turn_type,
                "road": curr_road,
                "distance_m": round(acc_dist_m),
            })
            curr_road = road_name
            acc_dist_m = seg_len
        else:
            acc_dist_m += seg_len

        prev_bearing = bearing

    instructions.append({
        "action": "Arrivée",
        "road": curr_road,
        "distance_m": round(acc_dist_m),
    })
    return instructions


def step_realtime_navigation(
    G: nx.MultiDiGraph,
    current_lat: float,
    current_lon: float,
    observed_speed_kmh: float,
    current_route_nodes: list[int],
    target_node: int,
    heading_deg: float | None = None,
    departure_hour: int = 17,
    weather: str = "clear",
    vehicle_type: str = "car",
    avoid_tolls: bool = False,
    avoid_bad_roads: bool = False,
    min_gain_minutes: float = 2.0,
) -> dict:
    u, v = ingest_gps_probe(G, current_lat, current_lon, observed_speed_kmh, heading_deg=heading_deg)
    live_penalties = get_live_telemetry_penalties(G)
    speed_mult = predict_speed_multipliers_from_stgcn(departure_hour=departure_hour, weather=weather)

    target_lat = float(G.nodes[target_node]["y"])
    target_lon = float(G.nodes[target_node]["x"])
    dist_to_target_sec = haversine_seconds(current_lat, current_lon, target_lat, target_lon, max_speed_kmh=36.0)
    if dist_to_target_sec <= 8.0 or v == target_node:
        return {
            "status": "arrived",
            "rerouted": False,
            "reason": "Vous êtes arrivé à destination.",
            "remaining_duration_min": 0.0,
            "remaining_distance_km": 0.0,
            "active_path": [target_node],
            "instructions": [],
            "live_probes_active": len(live_penalties),
        }

    best_live = time_dependent_astar(
        G,
        source=v,
        target=target_node,
        speed_multipliers=speed_mult,
        avoid_tolls=avoid_tolls,
        avoid_bad_roads=avoid_bad_roads,
        weather=weather,
        vehicle_type=vehicle_type,
        hazard_penalties=live_penalties,
    )

    on_planned_route = (v in current_route_nodes) or (u in current_route_nodes)

    if not on_planned_route:
        return {
            "status": "rerouted_off_route",
            "rerouted": True,
            "reason": "Déviation détectée (raccourci pris) : itinéraire recalculé depuis votre cap.",
            "remaining_duration_min": best_live["duration_min"],
            "remaining_distance_km": best_live["distance_km"],
            "time_saved_by_reroute_min": 0.0,
            "active_path": best_live["path"],
            "instructions": build_turn_by_turn_instructions(G, best_live["path"]),
            "live_probes_active": len(live_penalties),
        }

    idx_start = current_route_nodes.index(v) if v in current_route_nodes else current_route_nodes.index(u)
    remaining_old_nodes = current_route_nodes[idx_start:]
    old_remaining_sec = 0.0
    for a, b in zip(remaining_old_nodes[:-1], remaining_old_nodes[1:]):
        if G.has_edge(a, b):
            edge_data = min(G[a][b].values(), key=lambda d: float(d.get("travel_time", 10.0)))
            base_tt = float(edge_data.get("travel_time", 10.0))
            hz = live_penalties.get((a, b), 1.0)
            old_remaining_sec += (base_tt * hz) / max(speed_mult.get(0, 0.8), 0.25)

    old_remaining_min = round(old_remaining_sec / 60.0, 1)
    gain_min = round(max(0.0, old_remaining_min - best_live["duration_min"]), 1)

    if gain_min >= min_gain_minutes and best_live["path"] != remaining_old_nodes:
        return {
            "status": "rerouted_traffic",
            "rerouted": True,
            "reason": f"Ralentissement détecté devant vous : nouveau chemin plus rapide (-{gain_min} min).",
            "remaining_duration_min": best_live["duration_min"],
            "remaining_distance_km": best_live["distance_km"],
            "time_saved_by_reroute_min": gain_min,
            "active_path": best_live["path"],
            "instructions": build_turn_by_turn_instructions(G, best_live["path"]),
            "live_probes_active": len(live_penalties),
        }

    active = remaining_old_nodes if len(remaining_old_nodes) >= 2 else best_live["path"]
    return {
        "status": "on_route",
        "rerouted": False,
        "reason": "Itinéraire optimal maintenu.",
        "remaining_duration_min": old_remaining_min if old_remaining_min > 0 else best_live["duration_min"],
        "remaining_distance_km": best_live["distance_km"],
        "time_saved_by_reroute_min": 0.0,
        "active_path": active,
        "instructions": build_turn_by_turn_instructions(G, active),
        "live_probes_active": len(live_penalties),
    }


def extract_turn_by_turn_instructions(G: nx.MultiDiGraph, path: list[int]) -> list[dict]:
    if len(path) < 2:
        return []

    steps = []
    prev_bearing = None
    accum_dist_m = 0.0
    current_road = None

    for idx, (u, v) in enumerate(zip(path[:-1], path[1:])):
        edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        name = edge_data.get("name", "Voie locale")
        if isinstance(name, list):
            name = " / ".join(str(x) for x in name)
        road_name = str(name)
        seg_len = float(edge_data.get("length", 0.0))

        u_lat, u_lon = float(G.nodes[u]["y"]), float(G.nodes[u]["x"])
        v_lat, v_lon = float(G.nodes[v]["y"]), float(G.nodes[v]["x"])
        bearing = compute_bearing_deg(u_lat, u_lon, v_lat, v_lon)

        if idx == 0:
            current_road = road_name
            accum_dist_m = seg_len
        elif road_name == current_road:
            accum_dist_m += seg_len
        else:
            turn_label = "Continuer tout droit"
            if prev_bearing is not None:
                delta = (bearing - prev_bearing + 540.0) % 360.0 - 180.0
                if delta > 35.0:
                    turn_label = "Tourner à droite"
                elif delta < -35.0:
                    turn_label = "Tourner à gauche"

            steps.append({
                "instruction": f"{turn_label} sur {road_name}",
                "road_name": road_name,
                "distance_m": round(accum_dist_m),
                "node_id": u,
            })
            current_road = road_name
            accum_dist_m = seg_len

        prev_bearing = bearing

    steps.append({
        "instruction": f"Continuer sur {current_road} jusqu'à destination",
        "road_name": current_road or "Destination",
        "distance_m": round(accum_dist_m),
        "node_id": path[-1],
    })
    return steps


def step_realtime_navigation(
    G: nx.MultiDiGraph,
    current_lat: float,
    current_lon: float,
    observed_speed_kmh: float,
    current_route_nodes: list[int],
    target_node: int,
    heading_deg: float | None = None,
    departure_hour: int = 17,
    weather: str = "clear",
    vehicle_type: str = "car",
    avoid_tolls: bool = False,
    avoid_bad_roads: bool = False,
    min_gain_minutes: float = 2.0,
) -> dict:
    u, v = ingest_gps_probe(G, current_lat, current_lon, observed_speed_kmh, heading_deg=heading_deg)
    live_penalties = get_live_telemetry_penalties(G)
    speed_mult = predict_speed_multipliers_from_stgcn(departure_hour=departure_hour, weather=weather)

    target_lat = float(G.nodes[target_node]["y"])
    target_lon = float(G.nodes[target_node]["x"])
    dist_to_target_sec = haversine_seconds(current_lat, current_lon, target_lat, target_lon, max_speed_kmh=36.0)
    if dist_to_target_sec <= 8.0 or v == target_node:
        return {
            "status": "arrived",
            "rerouted": False,
            "reason": "Vous êtes arrivé à destination.",
            "remaining_duration_min": 0.0,
            "remaining_distance_km": 0.0,
            "active_path": [target_node],
            "instructions": [],
            "live_probes_active": len(live_penalties),
        }

    best_live = time_dependent_astar(
        G,
        source=v,
        target=target_node,
        speed_multipliers=speed_mult,
        avoid_tolls=avoid_tolls,
        avoid_bad_roads=avoid_bad_roads,
        weather=weather,
        vehicle_type=vehicle_type,
        hazard_penalties=live_penalties,
    )

    on_planned_route = (v in current_route_nodes) or (u in current_route_nodes)

    if not on_planned_route:
        return {
            "status": "rerouted_off_route",
            "rerouted": True,
            "reason": "Déviation détectée (raccourci pris) : itinéraire recalculé depuis votre position.",
            "remaining_duration_min": best_live["duration_min"],
            "remaining_distance_km": best_live["distance_km"],
            "time_saved_by_reroute_min": 0.0,
            "active_path": best_live["path"],
            "instructions": extract_turn_by_turn_instructions(G, best_live["path"]),
            "live_probes_active": len(live_penalties),
        }

    idx_start = current_route_nodes.index(v) if v in current_route_nodes else current_route_nodes.index(u)
    remaining_old_nodes = current_route_nodes[idx_start:]
    old_remaining_sec = 0.0
    for a, b in zip(remaining_old_nodes[:-1], remaining_old_nodes[1:]):
        if G.has_edge(a, b):
            edge_data = min(G[a][b].values(), key=lambda d: float(d.get("travel_time", 10.0)))
            base_tt = float(edge_data.get("travel_time", 10.0))
            hz = live_penalties.get((a, b), 1.0)
            old_remaining_sec += (base_tt * hz) / max(speed_mult.get(0, 0.8), 0.25)

    old_remaining_min = round(old_remaining_sec / 60.0, 1)
    gain_min = round(max(0.0, old_remaining_min - best_live["duration_min"]), 1)

    if gain_min >= min_gain_minutes and best_live["path"] != remaining_old_nodes:
        return {
            "status": "rerouted_traffic",
            "rerouted": True,
            "reason": f"Ralentissement détecté devant vous : nouveau chemin plus rapide (-{gain_min} min).",
            "remaining_duration_min": best_live["duration_min"],
            "remaining_distance_km": best_live["distance_km"],
            "time_saved_by_reroute_min": gain_min,
            "active_path": best_live["path"],
            "instructions": extract_turn_by_turn_instructions(G, best_live["path"]),
            "live_probes_active": len(live_penalties),
        }

    active_nodes = remaining_old_nodes if len(remaining_old_nodes) >= 2 else best_live["path"]
    return {
        "status": "on_route",
        "rerouted": False,
        "reason": "Itinéraire optimal maintenu.",
        "remaining_duration_min": old_remaining_min if old_remaining_min > 0 else best_live["duration_min"],
        "remaining_distance_km": best_live["distance_km"],
        "time_saved_by_reroute_min": 0.0,
        "active_path": active_nodes,
        "instructions": extract_turn_by_turn_instructions(G, active_nodes),
        "live_probes_active": len(live_penalties),
    }
