import os
import osmnx as ox
import networkx as nx

ox.settings.use_cache = True
ox.settings.log_console = False

def fetch_and_clean_abidjan_graph(
    place_name: str = "Abidjan, Côte d'Ivoire",
    raw_path: str = "data/raw/abidjan_raw.graphml",
    interim_path: str = "data/interim/abidjan_strongly_connected.graphml",
) -> nx.MultiDiGraph:
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    os.makedirs(os.path.dirname(interim_path), exist_ok=True)

    custom_filter = '["highway"~"motorway|trunk|primary|secondary|tertiary"]'
    print(f"[1/3] Extraction OpenStreetMap pour : {place_name}...")
    G_raw = ox.graph_from_place(place_name, network_type="drive", custom_filter=custom_filter)
    ox.save_graphml(G_raw, filepath=raw_path)
    print(f"      Graphe brut : {G_raw.number_of_nodes()} noeuds, {G_raw.number_of_edges()} aretes.")

    print("[2/3] Calcul des vitesses et temps de parcours de reference...")
    G_speed = ox.add_edge_speeds(G_raw)
    G_travel = ox.add_edge_travel_times(G_speed)

    print("[3/3] Extraction de la plus grande composante fortement connexe...")
    largest_scc = max(nx.strongly_connected_components(G_travel), key=len)
    G_clean = G_travel.subgraph(largest_scc).copy()
    ox.save_graphml(G_clean, filepath=interim_path)

    print(f"      Graphe nettoye : {G_clean.number_of_nodes()} noeuds, {G_clean.number_of_edges()} aretes.")
    return G_clean

if __name__ == "__main__":
    fetch_and_clean_abidjan_graph()
