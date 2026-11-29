import unicodedata

ABIDJAN_DIRECTORY = [
    # PLATEAU
    {"id": "plateau_cite_admin", "name": "Plateau - Cité Administrative", "commune": "Plateau", "lat": 5.3265, "lon": -4.0205, "tags": "bureau ministere centre commerce"},
    {"id": "plateau_sorbonne", "name": "Plateau - Place de la République / Sorbonne", "commune": "Plateau", "lat": 5.3208, "lon": -4.0168, "tags": "republique banque stade fhb"},
    {"id": "plateau_gare_sud", "name": "Plateau - Gare Lagunaire / Pont De Gaulle", "commune": "Plateau", "lat": 5.3165, "lon": -4.0155, "tags": "bateau bus lagune pont"},
    # COCODY
    {"id": "cocody_stjean", "name": "Cocody - Carrefour Saint-Jean", "commune": "Cocody", "lat": 5.3444, "lon": -4.0018, "tags": "eglise mermoz"},
    {"id": "cocody_2plateaux_vallon", "name": "Cocody - Deux Plateaux Vallon / Rue des Jardins", "commune": "Cocody", "lat": 5.3625, "lon": -3.9945, "tags": "restaurant maquis banque"},
    {"id": "cocody_angre_8e", "name": "Cocody - Angré 8ème Tranche", "commune": "Cocody", "lat": 5.3915, "lon": -3.9878, "tags": "carrefour priere djibi"},
    {"id": "cocody_angre_terminus", "name": "Cocody - Angré Terminus 81/82", "commune": "Cocody", "lat": 5.4022, "lon": -3.9825, "tags": "sotra bus"},
    {"id": "cocody_riviera2", "name": "Cocody - Carrefour Riviera 2", "commune": "Cocody", "lat": 5.3496, "lon": -3.9786, "tags": "ufhb universite"},
    {"id": "cocody_riviera3", "name": "Cocody - Riviera 3 / Cap Nord", "commune": "Cocody", "lat": 5.3542, "lon": -3.9615, "tags": "centre commercial lycee francais"},
    {"id": "cocody_palmeraie", "name": "Cocody - Riviera Palmeraie / Rond-point", "commune": "Cocody", "lat": 5.3685, "lon": -3.9562, "tags": "guiraud rosier"},
    {"id": "cocody_bonoumin", "name": "Cocody - Riviera Bonoumin / Abidjan Mall", "commune": "Cocody", "lat": 5.3612, "lon": -3.9718, "tags": "shopping mall"},
    {"id": "cocody_faya", "name": "Cocody - Carrefour Faya / Route de Bingerville", "commune": "Cocody", "lat": 5.3645, "lon": -3.9385, "tags": "jules verne"},
    {"id": "cocody_chu", "name": "Cocody - CHU de Cocody", "commune": "Cocody", "lat": 5.3518, "lon": -3.9905, "tags": "hopital urgence sante"},
    # YOPOUGON
    {"id": "yop_siporex", "name": "Yopougon - Carrefour Siporex", "commune": "Yopougon", "lat": 5.3468, "lon": -4.0672, "tags": "autoroute nord gare"},
    {"id": "yop_cosmos", "name": "Yopougon - Cosmos / Carrefour Maroc", "commune": "Yopougon", "lat": 5.3358, "lon": -4.0845, "tags": "cinema shopping"},
    {"id": "yop_figayo", "name": "Yopougon - Place Ficgayo / Rue Princesse", "commune": "Yopougon", "lat": 5.3315, "lon": -4.0752, "tags": "maquis mairie"},
    {"id": "yop_niangon", "name": "Yopougon - Niangon / Terminus 27", "commune": "Yopougon", "lat": 5.3245, "lon": -4.0965, "tags": "academie"},
    {"id": "yop_gesco", "name": "Yopougon - Carrefour Gesco / Autoroute", "commune": "Yopougon", "lat": 5.3615, "lon": -4.0985, "tags": "peage sortie nord"},
    {"id": "yop_chu", "name": "Yopougon - CHU de Yopougon", "commune": "Yopougon", "lat": 5.3485, "lon": -4.0812, "tags": "hopital sante"},
    # ADJAME & ATTECOUBE
    {"id": "adjame_liberte", "name": "Adjamé - Rond-point Liberté / Forum", "commune": "Adjamé", "lat": 5.3568, "lon": -4.0225, "tags": "marche gare gbaka"},
    {"id": "adjame_renault", "name": "Adjamé - Gare Renault / Boulevard Nangui Abrogoua", "commune": "Adjamé", "lat": 5.3492, "lon": -4.0245, "tags": "transport interieur"},
    {"id": "attecoube_4epont", "name": "Attécoubé - Échangeur 4ème Pont / Boribana", "commune": "Attécoubé", "lat": 5.3385, "lon": -4.0412, "tags": "pont yopougon"},
    # ABOBO
    {"id": "abobo_mairie", "name": "Abobo - Rond-point Mairie / Gare", "commune": "Abobo", "lat": 5.4168, "lon": -4.0162, "tags": "centre train"},
    {"id": "abobo_pk18", "name": "Abobo - PK18 / Agouéto", "commune": "Abobo", "lat": 5.4425, "lon": -4.0345, "tags": "route anyama"},
    {"id": "abobo_dokui", "name": "Abobo - Plateau Dokui", "commune": "Abobo", "lat": 5.3985, "lon": -4.0065, "tags": "zoo"},
    # MARCORY & TREICHVILLE
    {"id": "marcory_zone4", "name": "Marcory - Zone 4 / Rue Pierre et Marie Curie", "commune": "Marcory", "lat": 5.2935, "lon": -3.9772, "tags": "hotel restaurant"},
    {"id": "marcory_capsud", "name": "Marcory - Cap Sud / Boulevard VGE", "commune": "Marcory", "lat": 5.3025, "lon": -3.9942, "tags": "centre commercial"},
    {"id": "marcory_playce", "name": "Marcory - Playce Marcory / Pont HKB", "commune": "Marcory", "lat": 5.3075, "lon": -3.9815, "tags": "carrefour peage"},
    {"id": "treichville_gare", "name": "Treichville - Gare de Bassam / Pont FHB", "commune": "Treichville", "lat": 5.3082, "lon": -4.0115, "tags": "marche belleville"},
    {"id": "treichville_palais_sports", "name": "Treichville - Palais des Sports / Chu", "commune": "Treichville", "lat": 5.3015, "lon": -4.0068, "tags": "hopital sport"},
    # KOUMASSI & PORT-BOUET
    {"id": "koumassi_gc", "name": "Koumassi - Grand Carrefour", "commune": "Koumassi", "lat": 5.2948, "lon": -3.9565, "tags": "vge remblais"},
    {"id": "port_bouet_aeroport", "name": "Port-Bouët - Aéroport International FHB", "commune": "Port-Bouët", "lat": 5.2635, "lon": -3.9315, "tags": "avion vol"},
    {"id": "port_bouet_vridi", "name": "Port-Bouët - Zone Industrielle Vridi / Canal", "commune": "Port-Bouët", "lat": 5.2685, "lon": -3.9925, "tags": "port usine"},
]


def _normalize_str(s: str) -> str:
    nfkd = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in nfkd if not unicodedata.combining(c)).strip()


def search_abidjan_places(query: str, limit: int = 8) -> list[dict]:
    """
    Recherche intelligente multi-mots dans l'annuaire d'Abidjan (quartiers, carrefours,
    hopitaux, centres commerciaux, communes).
    """
    q_norm = _normalize_str(query)
    if not q_norm:
        return ABIDJAN_DIRECTORY[:limit]

    tokens = q_norm.split()
    scored = []
    for place in ABIDJAN_DIRECTORY:
        haystack = _normalize_str(f"{place['name']} {place['commune']} {place['tags']}")
        score = 0
        for tok in tokens:
            if tok in _normalize_str(place["name"]):
                score += 10
            elif tok in _normalize_str(place["commune"]):
                score += 6
            elif tok in haystack:
                score += 3
        if score > 0:
            scored.append((score, place))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:limit]]
