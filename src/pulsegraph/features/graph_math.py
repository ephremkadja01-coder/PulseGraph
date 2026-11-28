import os
import json
import numpy as np
import scipy.sparse as sp
import networkx as nx
import osmnx as ox


def compute_weighted_adjacency(
    G: nx.MultiDiGraph, sigma: float = None, epsilon: float = 0.05
) -> tuple[sp.csr_matrix, list]:
    """
    Construit la matrice d'adjacence ponderee creuse W via un noyau gaussien seuille :
    W_ij = exp(-d_ij^2 / sigma^2) si W_ij >= epsilon, sinon 0.
    """
    nodes = list(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(nodes)}
    n = len(nodes)

    rows, cols, lengths = [], [], []
    for u, v, data in G.edges(data=True):
        if u == v:
            continue
        length = float(data.get("length", 1.0))
        rows.append(node_to_idx[u])
        cols.append(node_to_idx[v])
        lengths.append(length)

    lengths_arr = np.array(lengths, dtype=np.float64)
    if sigma is None:
        sigma = float(np.std(lengths_arr)) if np.std(lengths_arr) > 0 else 1.0

    weights = np.exp(-(lengths_arr ** 2) / (sigma ** 2))
    mask = weights >= epsilon

    W = sp.csr_matrix(
        (weights[mask], (np.array(rows)[mask], np.array(cols)[mask])),
        shape=(n, n),
        dtype=np.float32,
    )
    # Symetrisation pour l'operateur de diffusion spectrale non-oriente
    W_sym = W.maximum(W.T)
    return W_sym, nodes


def compute_normalized_laplacian(W: sp.csr_matrix) -> sp.csr_matrix:
    """
    Calcule le Laplacien normalise symetrique : L_sym = I - D^(-1/2) * W * D^(-1/2).
    Ses valeurs propres sont strictement comprises dans l'intervalle.
    """
    n = W.shape[0]
    degrees = np.array(W.sum(axis=1)).flatten()

    # Eviter la division par zero sur d'eventuels noeuds isoles apres seuillage
    d_inv_sqrt = np.zeros_like(degrees, dtype=np.float32)
    non_zero = degrees > 0
    d_inv_sqrt[non_zero] = np.power(degrees[non_zero], -0.5)

    D_inv_sqrt = sp.diags(d_inv_sqrt)
    I = sp.eye(n, format="csr", dtype=np.float32)
    L_sym = I - (D_inv_sqrt @ W @ D_inv_sqrt)
    return L_sym.tocsr()


def compute_bottleneck_centrality(G: nx.MultiDiGraph, k_samples: int = 300) -> dict:
    """
    Calcule la centralite d'intermediarite des aretes (ponderee par le temps de parcours)
    pour identifier les goulets d'etranglement critiques d'Abidjan.
    """
    # Conversion en DiGraph simple en gardant le temps de parcours minimal entre deux noeuds
    G_simple = nx.DiGraph()
    for u, v, data in G.edges(data=True):
        tt = float(data.get("travel_time", data.get("length", 1.0)))
        name = data.get("name", "Axe sans nom")
        if isinstance(name, list):
            name = " / ".join(name)
        if not G_simple.has_edge(u, v) or tt < G_simple[u][v]["travel_time"]:
            G_simple.add_edge(u, v, travel_time=tt, name=name)

    k = min(k_samples, G_simple.number_of_nodes())
    edge_bc = nx.edge_betweenness_centrality(
        G_simple, k=k, weight="travel_time", normalized=True, seed=42
    )

    ranked_edges = sorted(edge_bc.items(), key=lambda x: x[1], reverse=True)
    top_critical = []
    for (u, v), score in ranked_edges[:10]:
        top_critical.append({
            "u": u,
            "v": v,
            "road_name": G_simple[u][v]["name"],
            "centrality_score": round(float(score), 6),
        })

    return {
        "full_scores": {f"{u}->{v}": float(s) for (u, v), s in edge_bc.items()},
        "top_10_critical_arteries": top_critical,
    }


def run_graph_math_pipeline(
    interim_path: str = "data/interim/abidjan_strongly_connected.graphml",
    processed_dir: str = "data/processed",
):
    os.makedirs(processed_dir, exist_ok=True)
    print("[1/4] Chargement du graphe nettoye d'Abidjan...")
    G = ox.load_graphml(interim_path)

    print("[2/4] Calcul de la matrice d'adjacence ponderee W...")
    W, nodes = compute_weighted_adjacency(G)
    sp.save_npz(os.path.join(processed_dir, "W_adjacency.npz"), W)

    print("[3/4] Calcul du Laplacien normalise symetrique L_sym...")
    L_sym = compute_normalized_laplacian(W)
    sp.save_npz(os.path.join(processed_dir, "L_normalized.npz"), L_sym)

    print("[4/4] Analyse de centralite (detection des axes critiques d'Abidjan)...")
    centrality_report = compute_bottleneck_centrality(G)
    with open(os.path.join(processed_dir, "centrality_report.json"), "w", encoding="utf-8") as f:
        json.dump(centrality_report, f, indent=2, ensure_ascii=False)

    print(f"\nMatrices sauvegardees dans {processed_dir}/ (dimension {W.shape[0]}x{W.shape[1]}).")
    print("\nTop 5 des axes les plus critiques d'Abidjan (Betweenness Centrality) :")
    for idx, item in enumerate(centrality_report["top_10_critical_arteries"][:5], 1):
        print(f"  {idx}. {item['road_name']} (score: {item['centrality_score']})")


if __name__ == "__main__":
    run_graph_math_pipeline()
