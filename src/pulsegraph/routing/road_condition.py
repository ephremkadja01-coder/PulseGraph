UNPAVED_SURFACES = {"unpaved", "dirt", "gravel", "ground", "sand", "earth", "mud", "compacted"}
BAD_SMOOTHNESS = {"bad", "very_bad", "horrible", "very_horrible", "impassable"}

# Voies strictement interdites aux vehicules (evite ravins, sentiers, chantiers, lagune)
FORBIDDEN_HIGHWAYS = {
    "track", "path", "footway", "pedestrian", "steps", "cycleway",
    "construction", "proposed", "abandoned", "bridleway", "corridor"
}
FORBIDDEN_ACCESS = {"no", "private", "agricultural", "forestry"}


def is_edge_physically_passable(edge_data: dict) -> bool:
    """
    Verifie qu'un troncon est une vraie route carrossable et non un sentier,
    un chantier, un passage inondable (ford) ou une zone interdite.
    """
    highway = str(edge_data.get("highway", "")).lower()
    if any(f in highway for f in FORBIDDEN_HIGHWAYS):
        return False

    access = str(edge_data.get("motor_vehicle", edge_data.get("access", ""))).lower()
    if any(a in access for a in FORBIDDEN_ACCESS):
        return False

    if str(edge_data.get("ford", "")).lower() in {"yes", "true", "1"}:
        return False

    return True


def get_edge_road_penalty(
    edge_data: dict,
    weather: str = "clear",
    vehicle_type: str = "car",
) -> tuple[float, bool]:
    """
    Evalue la qualite de chaussee d'un troncon OSM (surface, smoothness, highway)
    et retourne (multiplicateur_temps, est_voie_degradee).
    """
    if not is_edge_physically_passable(edge_data):
        return 999.0, True

    surface = str(edge_data.get("surface", "")).lower()
    smoothness = str(edge_data.get("smoothness", "")).lower()
    highway = str(edge_data.get("highway", "")).lower()

    is_unpaved = any(s in surface for s in UNPAVED_SURFACES)
    is_bad_smooth = any(b in smoothness for b in BAD_SMOOTHNESS)
    is_rough = is_unpaved or is_bad_smooth

    if not is_rough and "unclassified" in highway and not surface:
        return (1.18 if vehicle_type != "moto" else 1.05), False

    if not is_rough:
        return 1.0, False

    base_penalty = 1.45 if vehicle_type == "moto" else 2.45
    if weather == "light_rain":
        base_penalty *= 1.40
    elif weather == "heavy_rain":
        base_penalty *= 2.25

    return round(base_penalty, 2), True
