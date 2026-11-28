# Reperes urbains majeurs d'Abidjan (Latitude, Longitude, Commune)
ABIDJAN_LANDMARKS = {
    "plateau_cite_admin": {"name": "Plateau - Cité Administrative", "lat": 5.3364, "lon": -4.0267, "commune": "Plateau"},
    "cocody_riviera_2": {"name": "Cocody - Rond-Point Riviera 2", "lat": 5.3492, "lon": -3.9785, "commune": "Cocody"},
    "cocody_angre_8e": {"name": "Cocody - Angré 8ème Tranche", "lat": 5.3945, "lon": -3.9822, "commune": "Cocody"},
    "cocody_st_jean": {"name": "Cocody - Carrefour Saint-Jean", "lat": 5.3468, "lon": -4.0016, "commune": "Cocody"},
    "marcory_zone4": {"name": "Marcory - Zone 4 (Rue Pierre et Marie Curie)", "lat": 5.2952, "lon": -3.9765, "commune": "Marcory"},
    "marcory_cap_sud": {"name": "Marcory - Cap Sud / VGE", "lat": 5.3037, "lon": -3.9961, "commune": "Marcory"},
    "treichville_gare": {"name": "Treichville - Gare de Bassam / Pont De Gaulle", "lat": 5.3125, "lon": -4.0128, "commune": "Treichville"},
    "koumassi_grand_carrefour": {"name": "Koumassi - Grand Carrefour", "lat": 5.2918, "lon": -3.9542, "commune": "Koumassi"},
    "port_bouet_aeroport": {"name": "Port-Bouët - Aéroport FHB", "lat": 5.2562, "lon": -3.9315, "commune": "Port-Bouët"},
    "adjame_liberte": {"name": "Adjamé - Carrefour Liberté / Gare", "lat": 5.3568, "lon": -4.0235, "commune": "Adjamé"},
    "abobo_mairie": {"name": "Abobo - Rond-Point Mairie / Gare", "lat": 5.4161, "lon": -4.0159, "commune": "Abobo"},
    "yopougon_siporex": {"name": "Yopougon - Carrefour Siporex", "lat": 5.3485, "lon": -4.0682, "commune": "Yopougon"},
    "yopougon_cosmos": {"name": "Yopougon - Cosmos / Figayo", "lat": 5.3341, "lon": -4.0845, "commune": "Yopougon"},
}

# Zones basses d'Abidjan fortement ralenties en cas de forte pluie (ruissellement / accumulation)
FLOOD_PRONE_ZONES = [
    {"name": "Carrefour Indénié", "lat": 5.3415, "lon": -4.0185, "radius_km": 1.2},
    {"name": "Riviera Palmeraie / Barrage", "lat": 5.3665, "lon": -3.9612, "radius_km": 1.5},
    {"name": "Koumassi Remblais / Grand Carrefour", "lat": 5.2918, "lon": -3.9542, "radius_km": 1.5},
    {"name": "Yopougon Gesco / Autoroute", "lat": 5.3620, "lon": -4.0950, "radius_km": 1.5},
]
