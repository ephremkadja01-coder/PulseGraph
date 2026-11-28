import json
import torch
import torch.nn as nn
from pulsegraph.config import (
    MODELS_DIR,
    MODEL_WEIGHTS_PATH,
    SEQ_LEN,
    HORIZON,
    LEARNING_RATE,
    EPOCHS,
    SEED,
)
from pulsegraph.data.load_traffic import load_or_generate_traffic_tensor, create_dataloaders
from pulsegraph.models.stgcn import PulseSTGCN


def compute_metrics(preds: torch.Tensor, targets: torch.Tensor, mean: float, std: float) -> dict:
    """
    Denormalise les vitesses en km/h et calcule MAE, RMSE et MAPE.
    """
    preds_real = preds * std + mean
    targets_real = targets * std + mean

    mae = torch.mean(torch.abs(preds_real - targets_real)).item()
    rmse = torch.sqrt(torch.mean((preds_real - targets_real) ** 2)).item()
    mape = (torch.mean(torch.abs((targets_real - preds_real) / torch.clamp(targets_real, min=5.0))) * 100.0).item()
    return {"MAE_kmh": round(mae, 3), "RMSE_kmh": round(rmse, 3), "MAPE_pct": round(mape, 2)}


def train_stgcn(epochs: int = EPOCHS, lr: float = LEARNING_RATE):
    torch.manual_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Entrainement PulseSTGCN sur : {device}")

    speeds, adj_norm = load_or_generate_traffic_tensor()
    train_loader, val_loader, test_loader, scaler = create_dataloaders(speeds)
    adj_tensor = torch.tensor(adj_norm, dtype=torch.float32, device=device)

    model = PulseSTGCN(in_features=3, hidden_channels=32, seq_len=SEQ_LEN, horizon=HORIZON).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.HuberLoss(delta=1.0)

    best_val_loss = float("inf")
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            preds = model(x_batch, adj_tensor)
            loss = criterion(preds, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x_batch.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                preds = model(x_batch, adj_tensor)
                val_loss += criterion(preds, y_batch).item() * x_batch.size(0)
        val_loss /= len(val_loader.dataset)

        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5)})
        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), MODEL_WEIGHTS_PATH)

    # Evaluation finale sur le jeu de test chronologique
    model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location=device))
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for x_batch, y_batch in test_loader:
            x_batch = x_batch.to(device)
            all_preds.append(model(x_batch, adj_tensor).cpu())
            all_targets.append(y_batch)

    preds_cat = torch.cat(all_preds, dim=0)
    targets_cat = torch.cat(all_targets, dim=0)

    metrics_15m = compute_metrics(preds_cat[:, 2, :], targets_cat[:, 2, :], scaler["mean"], scaler["std"])
    metrics_30m = compute_metrics(preds_cat[:, 5, :], targets_cat[:, 5, :], scaler["mean"], scaler["std"])
    metrics_60m = compute_metrics(preds_cat[:, 11, :], targets_cat[:, 11, :], scaler["mean"], scaler["std"])

    report = {
        "best_val_loss": round(best_val_loss, 5),
        "horizon_15min": metrics_15m,
        "horizon_30min": metrics_30m,
        "horizon_60min": metrics_60m,
        "history": history,
    }
    report_path = MODELS_DIR / "training_metrics.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n--- Resultats Test Set (Vitesses reelles km/h) ---")
    print(f"Horizon +15 min : MAE = {metrics_15m['MAE_kmh']} km/h | RMSE = {metrics_15m['RMSE_kmh']} km/h | MAPE = {metrics_15m['MAPE_pct']}%")
    print(f"Horizon +30 min : MAE = {metrics_30m['MAE_kmh']} km/h | RMSE = {metrics_30m['RMSE_kmh']} km/h | MAPE = {metrics_30m['MAPE_pct']}%")
    print(f"Horizon +60 min : MAE = {metrics_60m['MAE_kmh']} km/h | RMSE = {metrics_60m['RMSE_kmh']} km/h | MAPE = {metrics_60m['MAPE_pct']}%")
    print(f"Modele sauvegarde dans : {MODEL_WEIGHTS_PATH}")


if __name__ == "__main__":
    train_stgcn()
