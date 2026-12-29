import math

ABIDJAN_LANDMARKS = {
    "plateau_centre": {"name": "Plateau - Cité Administrative / Commerce", "lat": 5.3265, "lon": -4.0205},
    "cocody_riviera2": {"name": "Cocody - Carrefour Riviera 2", "lat": 5.3496, "lon": -3.9786},
    "cocody_angre": {"name": "Cocody - Angré 8ème Tranche", "lat": 5.3915, "lon": -3.9878},
    "cocody_stjean": {"name": "Cocody - Carrefour Saint-Jean", "lat": 5.3444, "lon": -4.0018},
    "adjame_liberte": {"name": "Adjamé - Rond-point Liberté / Gare", "lat": 5.3568, "lon": -4.0225},
    "yopougon_siporex": {"name": "Yopougon - Carrefour Siporex", "lat": 5.3468, "lon": -4.0672},
    "yopougon_cosmos": {"name": "Yopougon - Cosmos / Maroc", "lat": 5.3358, "lon": -4.0845},
    "marcory_zone4": {"name": "Marcory - Zone 4 / Rue Pierre et Marie Curie", "lat": 5.2935, "lon": -3.9772},
    "marcory_cap_sud": {"name": "Marcory - Cap Sud / VGE", "lat": 5.3025, "lon": -3.9942},
    "treichville_gare": {"name": "Treichville - Gare de Bassam / Pont FHB", "lat": 5.3082, "lon": -4.0115},
    "koumassi_grand_carrefour": {"name": "Koumassi - Grand Carrefour", "lat": 5.2948, "lon": -3.9565},
    "port_bouet_aeroport": {"name": "Port-Bouët - Carrefour Aéroport FHB", "lat": 5.2635, "lon": -3.9315},
    "abobo_mairie": {"name": "Abobo - Rond-point Mairie / Gare", "lat": 5.4168, "lon": -4.0162},
    "attecoube_4epont": {"name": "Attécoubé - Sortie 4ème Pont", "lat": 5.3385, "lon": -4.0412},
}

# Points noirs de friction Gbaka / Woro-Woro / Taxis (stationnements anarchiques & rabattements)
GBAKA_FRICTION_HUBS = [
    {"name": "Adjamé Liberté / Gare", "lat": 5.3568, "lon": -4.0225, "radius_km": 0.65, "intensity": 1.0},
    {"name": "Yopougon Siporex", "lat": 5.3468, "lon": -4.0672, "radius_km": 0.60, "intensity": 0.95},
    {"name": "Koumassi Grand Carrefour", "lat": 5.2948, "lon": -3.9565, "radius_km": 0.60, "intensity": 0.95},
    {"name": "Abobo Rond-point Gare", "lat": 5.4168, "lon": -4.0162, "radius_km": 0.70, "intensity": 1.0},
    {"name": "Treichville Gare de Bassam", "lat": 5.3082, "lon": -4.0115, "radius_km": 0.50, "radius_km": 0.50, "intensity": 0.85},
    {"name": "Cocody Saint-Jean", "lat": 5.3444, "lon": -4.0018, "radius_km": 0.45, "intensity": 0.80},
    {"name": "Carrefour Indénié", "lat": 5.3415, "lon": -4.0185, "radius_km": 0.55, "intensity": 0.90},
]

VEHICLE_PROFILES = {
    "car": {
        "label": "Voiture Personnelle (Essence)",
        "base_l_per_100km": 8.2,
        "fuel_price_fcfa": 905,
        "lane_splitting_bonus": 1.00,  # Aucun faufilement dans les bouchons
    },
    "moto": {
        "label": "Moto (Livraison / Perso 125cc)",
        "base_l_per_100km": 3.2,
        "fuel_price_fcfa": 905,
        "lane_splitting_bonus": 1.38,  # +38% de vitesse relative dans les zones saturees
    },
    "van": {
        "label": "Fourgonnette / Utilitaire (Gasoil)",
        "base_l_per_100km": 7.6,
        "fuel_price_fcfa": 725,
        "lane_splitting_bonus": 0.92,  # Plus encombrant dans les rues etroites
    },
}

WEATHER_PROFILES = {
    "clear": {"label": "Temps sec / Dégagé", "speed_factor": 1.00, "extra_congestion": 0.00},
    "light_rain": {"label": "Pluie modérée", "speed_factor": 0.86, "extra_congestion": 0.10},
    "heavy_rain": {"label": "Forte pluie / Ruissellement", "speed_factor": 0.68, "extra_congestion": 0.22},
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * r * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))


def compute_gbaka_friction_factor(lat: float, lon: float) -> float:
    """
    Calcule le niveau de friction informelle (gbakas, woro-woro, arrets brusques) [0..1]
    autour d'une coordonnee GPS d'Abidjan.
    """
    max_f = 0.0
    for hub in GBAKA_FRICTION_HUBS:
        d = haversine_km(lat, lon, hub["lat"], hub["lon"])
        if d < hub["radius_km"]:
            score = hub["intensity"] * (1.0 - d / hub["radius_km"])
            if score > max_f:
                max_f = score
    return round(max_f, 3)


def predict_abidjan_speed_multipliers(
    departure_hour: int = 17,
    weather: str = "clear",
) -> dict[int, float]:
    """Return a transparent Abidjan prior for the next four 15-minute slots.

    The checked-in STGCN is trained with METR-LA observations. Its 207 sensor
    nodes do not correspond to Abidjan roads, so applying its output here would
    give a false city-specific forecast. Local GPS probes are applied separately
    by the routing layer; this function supplies only a coarse time/weather prior
    until an Abidjan training set is available.
    """
    weather_cfg = WEATHER_PROFILES.get(weather, WEATHER_PROFILES["clear"])
    try:
        from pulsegraph.models.abidjan_inference import predict_abidjan_speed_multipliers as predict_local

        local_forecast = predict_local(departure_hour, weather)
        if local_forecast is not None:
            return local_forecast
    except (ImportError, OSError, RuntimeError, ValueError, KeyError):
        # A stale or unavailable trained forecast must not prevent route planning.
        pass
    multipliers = {}
    for slot in range(4):
        hour = (departure_hour + slot * 0.25) % 24
        # Smooth rush-hour prior rather than a discontinuous all-hour penalty.
        morning_peak = math.exp(-0.5 * ((hour - 8.0) / 1.15) ** 2)
        evening_peak = math.exp(-0.5 * ((hour - 17.5) / 1.5) ** 2)
        rush_intensity = min(1.0, max(morning_peak, evening_peak))
        baseline = 0.94 - 0.32 * rush_intensity
        adjusted = baseline * weather_cfg["speed_factor"] - weather_cfg["extra_congestion"]
        multipliers[slot] = round(max(0.22, min(1.0, adjusted)), 3)
    return multipliers


# Kept for existing callers; this is no longer an STGCN prediction.
predict_speed_multipliers_from_stgcn = predict_abidjan_speed_multipliers


def estimate_fuel_and_cost(
    distance_km: float,
    duration_min: float,
    vehicle_type: str = "car",
) -> dict:
    profile = VEHICLE_PROFILES.get(vehicle_type, VEHICLE_PROFILES["car"])
    avg_speed_kmh = distance_km / max(duration_min / 60.0, 1e-3)

    congestion_surcharge = 1.0 + max(0.0, (40.0 - avg_speed_kmh) / 40.0) * 0.45
    liters = (distance_km / 100.0) * profile["base_l_per_100km"] * congestion_surcharge
    cost_fcfa = round(liters * profile["fuel_price_fcfa"])

    # Estimation du tarif equivalent VTC/Taxi Abidjan (Base 500F + 250F/km + 40F/min)
    vtc_estimate_fcfa = round(500 + distance_km * 250 + duration_min * 40) if distance_km > 0 else 0

    return {
        "vehicle_label": profile["label"],
        "fuel_liters": round(liters, 2),
        "fuel_cost_fcfa": int(cost_fcfa),
        "vtc_equivalent_fcfa": int(vtc_estimate_fcfa),
        "avg_speed_kmh": round(avg_speed_kmh, 1),
    }
ABIDJAN_TOLL_BRIDGES = ("pont henri konan bédié", "4ᵉ pont")
