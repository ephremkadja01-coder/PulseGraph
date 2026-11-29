import math
import time
import networkx as nx
from pulsegraph.routing.spatial_index import nearest_node_fast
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


def heading_aware_map_match(G: nx.MultiDiGraph, lat: float, lon: float, heading_deg: float | None = None) -> tuple[int, int]:
    center_node, _ = nearest_node_fast(G, lat, lon)
    candidate_nodes = {center_node} | {int(n) for n in list(G.predecessors(center_node)) + list(G.successors(center_node))}
    best_edge, best_score = None, float("inf")
    for u in candidate_nodes:
        u_lat, u_lon = float(G.nodes[u]["y"]), float(G.nodes[u]["x"])
        for v in G.successors(u):
            v_lat, v_lon = float(G.nodes[v]["y"]), float(G.nodes[v]["x"])
            dist_sec = haversine_seconds(lat, lon, 0.5 * (u_lat + v_lat), 0.5 * (u_lon + v_lon), max_speed_kmh=36.0)
            penalty = 0.0
            if heading_deg is not None:
                err = angular_diff_deg(heading_deg, compute_bearing_deg(u_lat, u_lon, v_lat, v_lon))
                penalty = 0.0 if err < 45.0 else (err * 0.15 if err < 105.0 else 500.0)
            if dist_sec + penalty < best_score:
                best_score, best_edge = dist_sec + penalty, (int(u), int(v))
    if best_edge is not None:
        return best_edge
    succs = list(G.successors(center_node))
    return (center_node, int(succs[0])) if succs else (center_node, center_node)


def ingest_gps_probe(G: nx.MultiDiGraph, lat: float, lon: float, observed_speed_kmh: float, heading_deg: float | None = None, is_parked: bool = False) -> tuple[int, int]:
    u, v = heading_aware_map_match(G, lat, lon, heading_deg=heading_deg)
    if is_parked or not G.has_edge(u, v):
        return u, v
    now, speed = time.time(), max(2.0, float(observed_speed_kmh))
    edge_data = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
    hw = str(edge_data.get("highway", "")).lower()
    if speed < 3.0 and ("residential" in hw or "living_street" in hw):
        return u, v
    LIVE_TELEMETRY_STORE[(u, v)] = {"speed_kmh": speed, "ts": now}
    if speed < 15.0:
        for p1 in G.predecessors(u):
            p1 = int(p1)
            LIVE_TELEMETRY_STORE.setdefault((p1, u), {"speed_kmh": max(4.0, speed * 1.35), "ts": now})
            for p2 in G.predecessors(p1):
                LIVE_TELEMETRY_STORE.setdefault((int(p2), p1), {"speed_kmh": max(8.0, speed * 1.75), "ts": now})
    return u, v


def get_live_telemetry_penalties(G: nx.MultiDiGraph, half_life_sec: float = 420.0) -> dict[tuple[int, int], float]:
    now, penalties, expired = time.time(), {}, []
    for edge, info in LIVE_TELEMETRY_STORE.items():
        age = now - info["ts"]
        if age > half_life_sec * 3.0:
            expired.append(edge)
            continue
        u, v = edge
        if G.has_edge(u, v):
            free_kmh = float(min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0))).get("speed_kph", 40.0))
            if info["speed_kmh"] < free_kmh * 0.85:
                mult = 1.0 + (min(free_kmh / max(info["speed_kmh"], 2.0), 12.0) - 1.0) * math.exp(-age / half_life_sec)
                if mult > 1.08:
                    penalties[edge] = round(mult, 2)
    for edge in expired:
        del LIVE_TELEMETRY_STORE[edge]
    return penalties


def extract_turn_by_turn_instructions(G: nx.MultiDiGraph, path: list[int]) -> list[dict]:
    if len(path) < 2:
        return []
    steps, prev_b, dist_m, cur_road = [], None, 0.0, None
    for idx, (u, v) in enumerate(zip(path[:-1], path[1:])):
        ed = min(G[u][v].values(), key=lambda d: float(d.get("travel_time", 10.0)))
        name = ed.get("name", "Voie locale")
        road = " / ".join(str(x) for x in name) if isinstance(name, list) else str(name)
        seg_len = float(ed.get("length", 0.0))
        b = compute_bearing_deg(float(G.nodes[u]["y"]), float(G.nodes[u]["x"]), float(G.nodes[v]["y"]), float(G.nodes[v]["x"]))
        if idx == 0:
            cur_road, dist_m = road, seg_len
        elif road == cur_road:
            dist_m += seg_len
        else:
            delta = ((b - prev_b + 540.0) % 360.0 - 180.0) if prev_b is not None else 0.0
            turn = "Tourner à droite" if delta > 35.0 else ("Tourner à gauche" if delta < -35.0 else "Continuer tout droit")
            steps.append({"instruction": f"{turn} sur {road}", "road_name": road, "distance_m": round(dist_m), "node_id": u})
            cur_road, dist_m = road, seg_len
        prev_b = b
    steps.append({"instruction": f"Continuer sur {cur_road} jusqu'à destination", "road_name": cur_road or "Destination", "distance_m": round(dist_m), "node_id": path[-1]})
    return steps


def step_realtime_navigation(
    G: nx.MultiDiGraph, current_lat: float, current_lon: float, observed_speed_kmh: float,
    current_route_nodes: list[int], target_node: int, heading_deg: float | None = None,
    departure_hour: int = 17, weather: str = "clear", vehicle_type: str = "car",
    avoid_tolls: bool = False, avoid_bad_roads: bool = False, min_gain_minutes: float = 2.0,
) -> dict:
    u, v = ingest_gps_probe(G, current_lat, current_lon, observed_speed_kmh, heading_deg=heading_deg)
    live_penalties = get_live_telemetry_penalties(G)
    speed_mult = predict_speed_multipliers_from_stgcn(departure_hour=departure_hour, weather=weather)

    if haversine_seconds(current_lat, current_lon, float(G.nodes[target_node]["y"]), float(G.nodes[target_node]["x"]), max_speed_kmh=36.0) <= 8.0 or v == target_node:
        return {"status": "arrived", "rerouted": False, "reason": "Vous êtes arrivé à destination.", "remaining_duration_min": 0.0, "remaining_distance_km": 0.0, "active_path": [target_node], "instructions": [], "live_probes_active": len(live_penalties)}

    on_planned_route = (v in current_route_nodes) or (u in current_route_nodes)
    if not on_planned_route and current_route_nodes:
        min_dist_m = min(
            haversine_seconds(current_lat, current_lon, float(G.nodes[n]["y"]), float(G.nodes[n]["x"]), max_speed_kmh=36.0) * 10.0
            for n in current_route_nodes[:40] if n in G.nodes
        )
        if min_dist_m <= 35.0:
            on_planned_route = True

    old_remaining_min = 0.0
    remaining_old_nodes: list[int] = []
    if on_planned_route and current_route_nodes:
        idx_start = current_route_nodes.index(v) if v in current_route_nodes else current_route_nodes.index(u)
        remaining_old_nodes = current_route_nodes[idx_start:]
        upcoming_edges = list(zip(remaining_old_nodes[:-1], remaining_old_nodes[1:]))
        route_has_new_jam = any(edge in live_penalties for edge in upcoming_edges)

        old_remaining_sec, rem_dist_m = 0.0, 0.0
        for a, b in upcoming_edges:
            if G.has_edge(a, b):
                ed = min(G[a][b].values(), key=lambda d: float(d.get("travel_time", 10.0)))
                rem_dist_m += float(ed.get("length", 0.0))
                old_remaining_sec += (float(ed.get("travel_time", 10.0)) * live_penalties.get((a, b), 1.0)) / max(speed_mult.get(0, 0.8), 0.25)
        old_remaining_min = round(old_remaining_sec / 60.0, 1)

        if not route_has_new_jam and len(remaining_old_nodes) >= 2:
            return {"status": "on_route_fast", "rerouted": False, "reason": "Voie dégagée devant vous : itinéraire optimal maintenu.", "remaining_duration_min": old_remaining_min, "remaining_distance_km": round(rem_dist_m / 1000.0, 2), "time_saved_by_reroute_min": 0.0, "active_path": remaining_old_nodes, "instructions": extract_turn_by_turn_instructions(G, remaining_old_nodes), "live_probes_active": len(live_penalties)}

    best_live = time_dependent_astar(G, source=v, target=target_node, speed_multipliers=speed_mult, avoid_tolls=avoid_tolls, avoid_bad_roads=avoid_bad_roads, weather=weather, vehicle_type=vehicle_type, hazard_penalties=live_penalties, departure_hour=departure_hour)
    if not on_planned_route:
        return {"status": "rerouted_off_route", "rerouted": True, "reason": "Déviation détectée : itinéraire recalculé depuis votre position et votre cap.", "remaining_duration_min": best_live["duration_min"], "remaining_distance_km": best_live["distance_km"], "time_saved_by_reroute_min": 0.0, "active_path": best_live["path"], "instructions": extract_turn_by_turn_instructions(G, best_live["path"]), "live_probes_active": len(live_penalties)}

    gain_min = round(max(0.0, old_remaining_min - best_live["duration_min"]), 1)
    if gain_min >= min_gain_minutes and best_live["path"] != remaining_old_nodes:
        return {"status": "rerouted_traffic", "rerouted": True, "reason": f"Ralentissement détecté devant vous : nouveau chemin plus rapide (-{gain_min} min).", "remaining_duration_min": best_live["duration_min"], "remaining_distance_km": best_live["distance_km"], "time_saved_by_reroute_min": gain_min, "active_path": best_live["path"], "instructions": extract_turn_by_turn_instructions(G, best_live["path"]), "live_probes_active": len(live_penalties)}

    active_nodes = remaining_old_nodes if len(remaining_old_nodes) >= 2 else best_live["path"]
    return {"status": "on_route", "rerouted": False, "reason": "Itinéraire optimal maintenu.", "remaining_duration_min": old_remaining_min if old_remaining_min > 0 else best_live["duration_min"], "remaining_distance_km": best_live["distance_km"], "time_saved_by_reroute_min": 0.0, "active_path": active_nodes, "instructions": extract_turn_by_turn_instructions(G, active_nodes), "live_probes_active": len(live_penalties)}
