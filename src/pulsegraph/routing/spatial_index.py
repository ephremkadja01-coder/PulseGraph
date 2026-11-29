import numpy as np
import networkx as nx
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
