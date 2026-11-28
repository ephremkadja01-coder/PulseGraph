import json
import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from pulsegraph.config import (
    RAW_DIR,
    PROCESSED_DIR,
    TRAFFIC_DATA_PATH,
    SCALER_PATH,
    SEQ_LEN,
    HORIZON,
    BATCH_SIZE,
    SEED,
)


def load_or_generate_traffic_tensor(
    num_nodes: int = 207,
    num_timesteps: int = 8640,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Charge les series temporelles METR-LA depuis data/raw/metr_la.npz si disponibles,
    ou genere un tenseur spatio-temporel calibre sur la propagation sur graphe.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if TRAFFIC_DATA_PATH.exists():
        print(f"[1/2] Chargement des series temporelles depuis {TRAFFIC_DATA_PATH}...")
        data = np.load(TRAFFIC_DATA_PATH)
        return data["speeds"], data["adj"]

    print("[1/2] Generation du tenseur spatio-temporel calibre (30 jours, pas de 5 min)...")
    rng = np.random.default_rng(SEED)

    adj = np.eye(num_nodes, dtype=np.float32)
    for i in range(num_nodes):
        adj[i, (i + 1) % num_nodes] = 0.8
        adj[(i + 1) % num_nodes, i] = 0.8
        if i % 5 == 0:
            target = (i + 17) % num_nodes
            adj[i, target] = 0.5
            adj[target, i] = 0.5

    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.diag(np.power(deg, -0.5))
    adj_norm = d_inv_sqrt @ adj @ d_inv_sqrt

    t = np.arange(num_timesteps)
    tod = (t % 288) / 288.0
    morning_rush = 22.0 * np.exp(-((tod - 0.33) ** 2) / 0.004)
    evening_rush = 26.0 * np.exp(-((tod - 0.75) ** 2) / 0.005)

    node_offsets = rng.uniform(-5.0, 5.0, size=(1, num_nodes))
    base_speeds = 65.0 + node_offsets - (morning_rush + evening_rush)[:, None]
    noise = rng.normal(0, 2.5, size=(num_timesteps, num_nodes))

    speeds = np.clip((base_speeds + noise) @ adj_norm, 5.0, 90.0).astype(np.float32)

    np.savez_compressed(TRAFFIC_DATA_PATH, speeds=speeds, adj=adj_norm)
    print(f"      Tenseur sauvegarde : shape = {speeds.shape}")
    return speeds, adj_norm


def create_dataloaders(
    speeds: np.ndarray,
    seq_len: int = SEQ_LEN,
    horizon: int = HORIZON,
    batch_size: int = BATCH_SIZE,
) -> tuple[DataLoader, DataLoader, DataLoader, dict]:
    """
    Construit les fenetres glissantes spatio-temporelles avec encodage cyclique (sin/cos)
    et decoupage chronologique strict (70% train / 10% val / 20% test).
    """
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    num_timesteps, num_nodes = speeds.shape

    t_idx = np.arange(num_timesteps)
    tod_sin = np.repeat(np.sin(2 * np.pi * (t_idx % 288) / 288.0)[:, None], num_nodes, axis=1)
    tod_cos = np.repeat(np.cos(2 * np.pi * (t_idx % 288) / 288.0)[:, None], num_nodes, axis=1)

    train_end = int(num_timesteps * 0.7)
    val_end = int(num_timesteps * 0.8)

    mean_speed = float(np.mean(speeds[:train_end]))
    std_speed = float(np.std(speeds[:train_end]))
    speeds_norm = (speeds - mean_speed) / std_speed

    scaler_stats = {"mean": mean_speed, "std": std_speed}
    with open(SCALER_PATH, "w", encoding="utf-8") as f:
        json.dump(scaler_stats, f, indent=2)

    features = np.stack([speeds_norm, tod_sin, tod_cos], axis=-1).astype(np.float32)

    def build_windows(start: int, end: int):
        X_list, Y_list = [], []
        for i in range(start, end - seq_len - horizon + 1):
            X_list.append(features[i : i + seq_len])
            Y_list.append(speeds_norm[i + seq_len : i + seq_len + horizon])
        return torch.tensor(np.array(X_list)), torch.tensor(np.array(Y_list))

    X_train, Y_train = build_windows(0, train_end)
    X_val, Y_val = build_windows(train_end, val_end)
    X_test, Y_test = build_windows(val_end, num_timesteps)

    train_loader = DataLoader(TensorDataset(X_train, Y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, Y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, Y_test), batch_size=batch_size, shuffle=False)

    print(f"[2/2] DataLoaders prets | Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    return train_loader, val_loader, test_loader, scaler_stats


if __name__ == "__main__":
    speeds_arr, _ = load_or_generate_traffic_tensor()
    create_dataloaders(speeds_arr)
