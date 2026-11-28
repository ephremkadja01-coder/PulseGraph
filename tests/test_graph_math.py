import numpy as np
import networkx as nx
from pulsegraph.features.graph_math import (
    compute_weighted_adjacency,
    compute_normalized_laplacian,
)


def test_laplacian_spectral_properties():
    G = nx.MultiDiGraph()
    G.add_edge(1, 2, length=100.0)
    G.add_edge(2, 3, length=150.0)
    G.add_edge(3, 4, length=120.0)
    G.add_edge(4, 1, length=200.0)

    W, nodes = compute_weighted_adjacency(G, sigma=150.0, epsilon=0.01)
    L = compute_normalized_laplacian(W).toarray()

    # 1. Verification de symetrie : L == L^T
    assert np.allclose(L, L.T, atol=1e-6), "Le Laplacien normalise doit etre symetrique."

    # 2. Verification du spectre : valeurs propres dans [0, 2]
    eigenvalues = np.linalg.eigvalsh(L)
    assert np.all(eigenvalues >= -1e-6), f"Valeur propre negative detectee : {eigenvalues.min()}"
    assert np.all(eigenvalues <= 2.0 + 1e-6), f"Valeur propre > 2 detectee : {eigenvalues.max()}"
