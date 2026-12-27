import numpy as np
import networkx as nx
import math
from scipy.spatial import cKDTree

_GRAPH_KDTREES: dict[int, tuple[cKDTree, np.ndarray]] = {}


def get_graph_kdtree(G: nx.MultiDiGraph) -> tuple[cKDTree, np.ndarray]:
    gid = id(G)
    if gid not in _GRAPH_KDTREES:
        node_ids = np.array(list(G.nodes()), dtype=np.int64)
        lats = np.array([float(G.nodes[n]["y"]) for n in node_ids], dtype=np.float64)
        lons = np.array([float(G.nodes[n]["x"]) for n in node_ids], dtype=np.float64)
        coords_m = np.column_stack((lats * 111320.0, lons * 110830.0))
        _GRAPH_KDTREES[gid] = (cKDTree(coords_m), node_ids)
    return _GRAPH_KDTREES[gid]


def nearest_node_fast(G: nx.MultiDiGraph, lat: float, lon: float) -> tuple[int, float]:
    tree, node_ids = get_graph_kdtree(G)
    dist_m, idx = tree.query([lat * 111320.0, lon * 110830.0], k=1)
    return int(node_ids[idx]), float(dist_m)


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dlon = math.radians(lon2 - lon1)
    y = math.sin(dlon) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlon)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _distance_to_edge_m(
    G: nx.MultiDiGraph,
    u: int,
    v: int,
    edge_data: dict,
    lat: float,
    lon: float,
) -> float:
    """Approximate point-to-polyline distance in local metres, including OSM geometry."""
    geometry = edge_data.get("geometry")
    try:
        coordinates = list(geometry.coords) if geometry is not None else []
    except (AttributeError, NotImplementedError):
        coordinates = []
    if len(coordinates) < 2:
        coordinates = [
            (float(G.nodes[u]["x"]), float(G.nodes[u]["y"])),
            (float(G.nodes[v]["x"]), float(G.nodes[v]["y"])),
        ]

    ref_lat = math.radians(lat)
    scale_x = 111320.0 * math.cos(ref_lat)
    scale_y = 110574.0
    px, py = 0.0, 0.0
    points = [((float(x) - lon) * scale_x, (float(y) - lat) * scale_y) for x, y in coordinates]
    best_sq = float("inf")
    for (x1, y1), (x2, y2) in zip(points[:-1], points[1:]):
        dx, dy = x2 - x1, y2 - y1
        length_sq = dx * dx + dy * dy
        if length_sq <= 1e-12:
            t = 0.0
        else:
            t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / length_sq))
        ex, ey = x1 + t * dx, y1 + t * dy
        best_sq = min(best_sq, (px - ex) ** 2 + (py - ey) ** 2)
    return math.sqrt(best_sq)


def nearest_directed_edge_fast(
    G: nx.MultiDiGraph,
    lat: float,
    lon: float,
    heading_deg: float | None = None,
    *,
    candidate_nodes: int = 8,
) -> tuple[tuple[int, int], float]:
    """Map-match a GPS point to the nearest directed edge, not merely a nearby node.

    Nearby node endpoints seed a small candidate set. Edge geometries are then
    projected onto a local metre coordinate system so long road segments can be
    matched from their middle as well as from an intersection.
    """
    if not G.is_directed():
        raise TypeError("Le graphe doit être dirigé pour choisir le sens de circulation.")
    tree, node_ids = get_graph_kdtree(G)
    k = max(1, min(int(candidate_nodes), len(node_ids)))
    _, nearest_indices = tree.query([lat * 111320.0, lon * 110830.0], k=k)
    nearest_ids = np.atleast_1d(nearest_indices)
    seed_nodes = {int(node_ids[index]) for index in nearest_ids}
    candidate_edges: set[tuple[int, int]] = set()
    for node in seed_nodes:
        candidate_edges.update((int(node), int(v)) for v in G.successors(node))
        candidate_edges.update((int(u), int(node)) for u in G.predecessors(node))
    if not candidate_edges:
        raise ValueError("Aucune arête dirigée disponible autour de la position.")

    best_edge: tuple[int, int] | None = None
    best_score = float("inf")
    best_distance = float("inf")
    for u, v in candidate_edges:
        edge_set = G.get_edge_data(u, v) or {}
        distance_m = min(
            _distance_to_edge_m(G, u, v, edge_data, lat, lon)
            for edge_data in edge_set.values()
        )
        heading_penalty_m = 0.0
        if heading_deg is not None:
            expected = _bearing_deg(
                float(G.nodes[u]["y"]), float(G.nodes[u]["x"]),
                float(G.nodes[v]["y"]), float(G.nodes[v]["x"]),
            )
            angle = abs((float(heading_deg) - expected + 180.0) % 360.0 - 180.0)
            heading_penalty_m = max(0.0, angle - 55.0) * 2.0
        score = distance_m + heading_penalty_m
        if score < best_score:
            best_edge, best_score, best_distance = (u, v), score, distance_m
    if best_edge is None:
        raise ValueError("Aucune arête dirigée exploitable à proximité.")
    return best_edge, best_distance
