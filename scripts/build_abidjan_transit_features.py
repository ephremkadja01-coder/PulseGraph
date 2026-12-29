"""Map Abidjan's 2021 GTFS paratransit lines and stops onto the OSM road graph.

This produces spatial context features only. GTFS routes and schedules are not
traffic-speed labels and must not be used to claim a measured congestion model.
"""

import argparse
import csv
import json
import math
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import networkx as nx
import numpy as np
import osmnx as ox
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pulsegraph.config import (
    ABIDJAN_GTFS_PATH,
    ABIDJAN_TRANSIT_FEATURES_PATH,
    INTERIM_GRAPH_PATH,
)


def _read_csv(archive: zipfile.ZipFile, name: str) -> list[dict[str, str]]:
    with archive.open(name) as raw:
        return list(csv.DictReader((line.decode("utf-8-sig") for line in raw)))


def _is_informal(route: dict[str, str], agency_names: dict[str, str]) -> str | None:
    text = " ".join((route.get("route_long_name", ""), agency_names.get(route.get("agency_id", ""), "")))
    normal = text.casefold()
    if "woro" in normal or "taxi communal" in normal:
        return "woro"
    if "gbaka" in normal:
        return "gbaka"
    return None


def _node_index(graph: nx.MultiDiGraph) -> tuple[np.ndarray, np.ndarray, cKDTree]:
    ids = np.asarray(list(graph.nodes()), dtype=np.int64)
    lat = np.asarray([float(graph.nodes[n]["y"]) for n in ids], dtype=np.float64)
    lon = np.asarray([float(graph.nodes[n]["x"]) for n in ids], dtype=np.float64)
    # A local tangent plane is sufficient for nearest-node matching in Abidjan.
    coords = np.column_stack((lat * 110574.0, lon * 111320.0 * math.cos(math.radians(5.35))))
    return ids, coords, cKDTree(coords)


def build_features(graph_path: Path, gtfs_path: Path, output_path: Path) -> dict:
    graph = ox.load_graphml(graph_path)
    node_ids, _, tree = _node_index(graph)

    with zipfile.ZipFile(gtfs_path) as archive:
        agencies = {r["agency_id"]: r.get("agency_name", "") for r in _read_csv(archive, "agency.txt")}
        routes = {r["route_id"]: r for r in _read_csv(archive, "routes.txt")}
        informal_modes = {rid: _is_informal(route, agencies) for rid, route in routes.items()}
        informal_modes = {rid: mode for rid, mode in informal_modes.items() if mode}
        trips = _read_csv(archive, "trips.txt")
        shape_routes: dict[str, set[str]] = defaultdict(set)
        route_shapes: dict[str, set[str]] = defaultdict(set)
        for trip in trips:
            route_id, shape_id = trip["route_id"], trip.get("shape_id", "")
            if route_id in informal_modes and shape_id:
                shape_routes[shape_id].add(route_id)
                route_shapes[route_id].add(shape_id)

        edge_routes: dict[tuple[int, int], set[str]] = defaultdict(set)
        grouped_shape: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
        for row in _read_csv(archive, "shapes.txt"):
            sid = row["shape_id"]
            if sid in shape_routes:
                grouped_shape[sid].append((
                    int(row.get("shape_pt_sequence", "0")),
                    float(row["shape_pt_lat"]),
                    float(row["shape_pt_lon"]),
                ))

        snapped_points = 0
        mapped_points = 0
        for shape_id, points in grouped_shape.items():
            points.sort(key=lambda p: p[0])
            coords = np.asarray([
                [lat * 110574.0, lon * 111320.0 * math.cos(math.radians(5.35))]
                for _, lat, lon in points
            ], dtype=np.float64)
            distances, indices = tree.query(coords, k=1)
            route_ids = shape_routes[shape_id]
            previous_node = None
            previous_valid = False
            for distance_m, node_index in zip(distances, indices):
                snapped_points += 1
                valid = float(distance_m) <= 180.0
                node = int(node_ids[int(node_index)]) if valid else None
                if valid:
                    mapped_points += 1
                if valid and previous_valid and node != previous_node and graph.has_edge(previous_node, node):
                    edge_routes[(previous_node, node)].update(route_ids)
                previous_node, previous_valid = node, valid

        # A stop is connected to each incident directed road edge at its nearest node.
        stop_memberships: dict[str, set[str]] = defaultdict(set)
        trip_routes = {t["trip_id"]: t["route_id"] for t in trips}
        for row in _read_csv(archive, "stop_times.txt"):
            route_id = trip_routes.get(row.get("trip_id", ""))
            if route_id in informal_modes:
                stop_memberships[row["stop_id"]].add(route_id)

        informal_stop_nodes: dict[int, set[str]] = defaultdict(set)
        for stop in _read_csv(archive, "stops.txt"):
            route_ids = stop_memberships.get(stop["stop_id"])
            if not route_ids:
                continue
            lat, lon = float(stop["stop_lat"]), float(stop["stop_lon"])
            point = [lat * 110574.0, lon * 111320.0 * math.cos(math.radians(5.35))]
            distance_m, idx = tree.query(point, k=1)
            if float(distance_m) <= 180.0:
                informal_stop_nodes[int(node_ids[int(idx)])].add(stop["stop_id"])

        edge_payload: dict[str, dict[str, int]] = {}
        for (u, v), route_ids in edge_routes.items():
            gbaka_count = sum(informal_modes[rid] == "gbaka" for rid in route_ids)
            woro_count = sum(informal_modes[rid] == "woro" for rid in route_ids)
            nearby_stops = informal_stop_nodes.get(u, set()) | informal_stop_nodes.get(v, set())
            stop_count = len(nearby_stops)
            edge_payload[f"{u}->{v}"] = {
                "gbaka_route_count": gbaka_count,
                "woro_route_count": woro_count,
                "informal_stop_count": stop_count,
            }

        feed_info = _read_csv(archive, "feed_info.txt")

    payload = {
        "schema_version": 1,
        "source": "DigitalTransport4Africa / Jungle Bus / OSM-CI Abidjan GTFS 2021",
        "feed_version": feed_info[0].get("feed_version") if feed_info else None,
        "feed_start_date": feed_info[0].get("feed_start_date") if feed_info else None,
        "feed_end_date": feed_info[0].get("feed_end_date") if feed_info else None,
        "informal_route_count": len(informal_modes),
        "gbaka_route_count": sum(mode == "gbaka" for mode in informal_modes.values()),
        "woro_route_count": sum(mode == "woro" for mode in informal_modes.values()),
        "shape_points_mapped": mapped_points,
        "shape_points_total": snapped_points,
        "edges_with_informal_routes": len(edge_payload),
        "edges": edge_payload,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=INTERIM_GRAPH_PATH)
    parser.add_argument("--gtfs", type=Path, default=ABIDJAN_GTFS_PATH)
    parser.add_argument("--output", type=Path, default=ABIDJAN_TRANSIT_FEATURES_PATH)
    args = parser.parse_args()
    result = build_features(args.graph, args.gtfs, args.output)
    print(json.dumps({k: v for k, v in result.items() if k != "edges"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
