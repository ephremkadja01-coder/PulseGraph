UNPAVED_SURFACES = {"unpaved", "dirt", "gravel", "ground", "sand", "earth", "mud", "compacted"}
BAD_SMOOTHNESS = {"bad", "very_bad", "horrible", "very_horrible", "impassable"}


def get_edge_road_penalty(
    edge_data: dict,
    weather: str = "clear",
    vehicle_type: str = "car",
) -> tuple[float, bool]:
    """
    Evalue la qualite de chaussee d'un troncon OSM (surface, smoothness, highway)
    et retourne (multiplicateur_temps, est_voie_degradee).
    """
    surface = str(edge_data.get("surface", "")).lower()
    smoothness = str(edge_data.get("smoothness", "")).lower()
    highway = str(edge_data.get("highway", "")).lower()

    is_unpaved = any(s in surface for s in UNPAVED_SURFACES)
    is_bad_smooth = any(s in smoothness for s in BAD_SMOOTHNESS)
    is_rough = is_unpaved or is_bad_smooth

    if not is_rough and "unclassified" in highway and not surface:
        # Voie de quartier non renseignee : leger ralentissement preventif pour voiture
        return (1.15 if vehicle_type != "moto" else 1.05), False

    if not is_rough:
        return 1.0, False

    # Voie non bitumee / nids-de-poule : fort impact voiture, impact modere moto
    base_penalty = 1.45 if vehicle_type == "moto" else 2.35
    if weather == "light_rain":
        base_penalty *= 1.35
    elif weather == "heavy_rain":
        base_penalty *= 2.10  # Boue / ornieres sous forte pluie

    return round(base_penalty, 2), True
