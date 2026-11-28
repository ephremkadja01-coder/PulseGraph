import json
import math
import numpy as np
import torch
from pulsegraph.config import MODEL_WEIGHTS_PATH, SCALER_PATH, TRAFFIC_DATA_PATH
from pulsegraph.models.stgcn import PulseSTGCN

# Reperes locaux d'Abidjan (Pickup / Drop-offs realistes)
ABIDJAN_LANDMARKS = {
    "plateau_centre": {"name": "Plateau - Cite Administrative / Commerce", "lat": 5.3265, "lon": -4.0205},
    "cocody_riviera2": {"name": "Cocody - Carrefour Riviera 2", "lat": 5.3496, "lon": -3.9786},
    "cocody_angre": {"name": "Cocody - Angre 8e Tranche", "lat": 5.3915, "lon": -3.9878},
    "cocody_stjean": {"name": "Cocody - Carrefour Saint-Jean", "lat": 5.3444, "lon": -4.0018},
    "adjame_liberte": {"name": "Adjame - Rond-point Liberte / Gare", "lat": 5.3568, "lon": -4.0225},
    "yopougon_siporex": {"name": "Yopougon - Carrefour Siporex", "lat": 5.3468, "lon": -4.0672},
    "yopougon_cosmos": {"name": "Yopougon - Cosmos / Maroc", "lat": 5.3358, "lon": -4.0845},
    "marcory_zone4": {"name": "Marcory - Zone 4 / Rue Pierre et Marie Curie", "lat": 5.2935, "lon": -3.9772},
    "marcory_cap_sud": {"name": "Marcory - Cap Sud / VGE", "lat": 5.3025, "lon": -3.9942},
    "treichville_gare": {"name": "Treichville - Gare de Bassam / Pont FHB", "lat": 5.3082, "lon": -4.0115},
    "koumassi_grand_carrefour": {"name": "Koumassi - Grand Carrefour", "lat": 5.2948, "lon": -3.9565},
    "port_bouet_aeroport": {"name": "Port-Bouet - Carrefour Aeroport FHB", "lat": 5.2635, "lon": -3.9315},
    "abobo_mairie": {"name": "Abobo - Rond-point Mairie / Gare", "lat": 5.4168, "lon": -4.0162},
    "attecoube_4epont": {"name": "Attecoube - Sortie 4e Pont", "lat": 5.3385, "lon": -4.0412},
}

# Parametres energetiques Abidjan (Prix officiels hydrocarbures CI)
VEHICLE_PROFILES = {
    "moto": {
        "label": "Moto Livraison (125cc)",
        "base_l_per_100km": 3.2,
        "fuel_price_fcfa": 905,  # Super sans plomb
    },
    "van": {
        "label": "Fourgonnette / Utilitaire",
        "base_l_per_100km": 7.6,
        "fuel_price_fcfa": 725,  # Gasoil
    },
}

WEATHER_PROFILES = {
    "clear": {"label": "Temps sec / Degage", "speed_factor": 1.00, "extra_congestion": 0.00},
    "light_rain": {"label": "Pluie moderee", "speed_factor": 0.86, "extra_congestion": 0.10},
    "heavy_rain": {"label": "Forte pluie / Ruissellement", "speed_factor": 0.68, "extra_congestion": 0.22},
}


def predict_speed_multipliers_from_stgcn(
    departure_hour: int = 17,
    weather: str = "clear",
) -> dict[int, float]:
    """
    Interroge le modele PulseSTGCN entraine (models/pulse_stgcn.pt) pour l'heure de depart
    donnee (0..23h) et combine sa prediction spatio-temporelle avec l'impact meteo.
    Retourne les multiplicateurs de vitesse par tranche de 15 min : {0, 1, 2, 3}.
    """
    weather_cfg = WEATHER_PROFILES.get(weather, WEATHER_PROFILES["clear"])
    slot_288 = int((departure_hour % 24) * 12)  # 12 pas de 5 min par heure

    if MODEL_WEIGHTS_PATH.exists() and SCALER_PATH.exists() and TRAFFIC_DATA_PATH.exists():
        with open(SCALER_PATH, "r", encoding="utf-8") as f:
            scaler = json.load(f)
        data = np.load(TRAFFIC_DATA_PATH)
        speeds = data["speeds"]
        adj_norm = torch.tensor(data["adj"], dtype=torch.float32)

        # Selection d'une fenetre historique correspondant a l'heure demandee
        start_idx = max(0, slot_288 - 12)
        hist_speeds = speeds[start_idx : start_idx + 12]
        if len(hist_speeds) < 12:
            hist_speeds = speeds[:12]

        num_nodes = speeds.shape[1]
        t_idx = np.arange(start_idx, start_idx + 12)
        tod_sin = np.repeat(np.sin(2 * np.pi * (t_idx % 288) / 288.0)[:, None], num_nodes, axis=1)
        tod_cos = np.repeat(np.cos(2 * np.pi * (t_idx % 288) / 288.0)[:, None], num_nodes, axis=1)

        speeds_norm = (hist_speeds - scaler["mean"]) / scaler["std"]
        x_np = np.stack([speeds_norm, tod_sin, tod_cos], axis=-1).astype(np.float32)
        x_tensor = torch.tensor(x_np).unsqueeze(0)  # (1, 12, N, 3)

        model = PulseSTGCN(in_features=3, hidden_channels=32, seq_len=12, horizon=12)
        model.load_state_dict(torch.load(MODEL_WEIGHTS_PATH, map_location="cpu"))
        model.eval()

        with torch.no_grad():
            preds_norm = model(x_tensor, adj_norm).squeeze(0).numpy()  # (12, N)

        preds_kmh = preds_norm * scaler["std"] + scaler["mean"]
        free_flow_ref = 65.0

        # Agregation par tranches de 15 min (3 pas de 5 min par tranche)
        multipliers = {}
        for slot in range(4):
            chunk_kmh = float(np.mean(preds_kmh[slot * 3 : (slot + 1) * 3]))
            ratio = (chunk_kmh / free_flow_ref) * weather_cfg["speed_factor"] - weather_cfg["extra_congestion"]
            multipliers[slot] = round(max(0.20, min(1.05, ratio)), 3)
        return multipliers

    # Fallback analytique si poids absents
    is_rush = (7 <= departure_hour <= 9) or (16 <= departure_hour <= 19)
    base = 0.62 if is_rush else 0.94
    adj_base = max(0.22, base * weather_cfg["speed_factor"] - weather_cfg["extra_congestion"])
    return {0: round(adj_base, 3), 1: round(adj_base * 0.92, 3), 2: round(adj_base * 0.90, 3), 3: round(adj_base * 0.96, 3)}


def estimate_fuel_and_cost(
    distance_km: float,
    duration_min: float,
    vehicle_type: str = "moto",
) -> dict:
    """
    Estime la consommation de carburant (Litres) et le cout en FCFA en integrant
    la surconsommation liee aux ralentissements/embouteillages (vitesse moyenne faible).
    """
    profile = VEHICLE_PROFILES.get(vehicle_type, VEHICLE_PROFILES["moto"])
    avg_speed_kmh = distance_km / max(duration_min / 60.0, 1e-3)

    # Plus la vitesse moyenne chute sous 40 km/h (bouchons), plus la consommation au km augmente
    congestion_surcharge = 1.0 + max(0.0, (40.0 - avg_speed_kmh) / 40.0) * 0.45
    liters = (distance_km / 100.0) * profile["base_l_per_100km"] * congestion_surcharge
    cost_fcfa = round(liters * profile["fuel_price_fcfa"])

    return {
        "vehicle_label": profile["label"],
        "fuel_liters": round(liters, 2),
        "fuel_cost_fcfa": int(cost_fcfa),
        "avg_speed_kmh": round(avg_speed_kmh, 1),
    }
