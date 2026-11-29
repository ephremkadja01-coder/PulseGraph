import osmnx as ox
import networkx as nx
from pulsegraph.config import RAW_GRAPH_PATH, INTERIM_GRAPH_PATH


def fetch_and_clean_abidjan_graph() -> nx.MultiDiGraph:
    """
    Extrait le reseau routier carrossable complet d'Abidjan (axes majeurs +
    voies secondaires, tertiaires et rues residentielles) depuis OpenStreetMap.
    """
    place_name = "Abidjan, Côte d'Ivoire"
    custom_filter = (
        '["highway"~"motorway|motorway_link|trunk|trunk_link|primary|primary_link|'
        'secondary|secondary_link|tertiary|tertiary_link|unclassified|residential|living_street"]'
    )

    print(f"Téléchargement du réseau routier complet d'{place_name} via OpenStreetMap...")
    G = ox.graph_from_place(place_name, network_type="drive", custom_filter=custom_filter, simplify=True)

    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)

    RAW_GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G, RAW_GRAPH_PATH)

    # Extraction de la plus grande composante fortement connexe pour garantir qu'aucun noeud n'est un cul-de-sac isole
    largest_scc = max(nx.strongly_connected_components(G), key=len)
    G_clean = G.subgraph(largest_scc).copy()

    INTERIM_GRAPH_PATH.parent.mkdir(parents=True, exist_ok=True)
    ox.save_graphml(G_clean, INTERIM_GRAPH_PATH)
    print(f"Graphe complet sauvegardé : {G_clean.number_of_nodes()} noeuds, {G_clean.number_of_edges()} arêtes.")
    return G_clean


if __name__ == "__main__":
    fetch_and_clean_abidjan_graph()
