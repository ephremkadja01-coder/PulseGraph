from pulsegraph.data.fetch_osm import fetch_and_clean_abidjan_graph
from pulsegraph.features.graph_math import run_graph_math_pipeline
from pulsegraph.data.load_traffic import load_or_generate_traffic_tensor, create_dataloaders


def main():
    print("=== [PIPELINE DATA] Demarrage de la construction du dataset PulseGraph ===")
    fetch_and_clean_abidjan_graph()
    run_graph_math_pipeline()
    speeds, _ = load_or_generate_traffic_tensor()
    create_dataloaders(speeds)
    print("=== [PIPELINE DATA] Termine avec succes ===")


if __name__ == "__main__":
    main()
