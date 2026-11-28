import os
from pathlib import Path

PROJECT_ROOT = Path(os.path.abspath(__file__)).parent.parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"

RAW_GRAPH_PATH = RAW_DIR / "abidjan_raw.graphml"
INTERIM_GRAPH_PATH = INTERIM_DIR / "abidjan_strongly_connected.graphml"
ADJACENCY_PATH = PROCESSED_DIR / "W_adjacency.npz"
LAPLACIAN_PATH = PROCESSED_DIR / "L_normalized.npz"
CENTRALITY_PATH = PROCESSED_DIR / "centrality_report.json"

TRAFFIC_DATA_PATH = RAW_DIR / "metr_la.npz"
SCALER_PATH = PROCESSED_DIR / "scaler_stats.json"
MODEL_WEIGHTS_PATH = MODELS_DIR / "pulse_stgcn.pt"

SEQ_LEN = 12
HORIZON = 12
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
EPOCHS = 15
SEED = 42
