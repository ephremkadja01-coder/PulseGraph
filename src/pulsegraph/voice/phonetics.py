import re

ABIDJAN_PHONETIC_MAP = {
    r"\bVGE\b": "Boulevard Valéry Giscard d'Estaing",
    r"\bHKB\b": "Pont Henri Konan Bédié",
    r"\bFHB\b": "Félix Houphouët-Boigny",
    r"4ᵉ": "quatrième",
    r"4e\b": "quatrième",
    r"8ᵉ": "huitième",
    r"8e\b": "huitième",
    r"\bBd\b": "Boulevard",
    r"\bAv\b": "Avenue",
    r"\bRte\b": "Route",
    r"\bCarf\b": "Carrefour",
}


def normalize_abidjan_voice_text(raw_text: str) -> str:
    """
    Transforme une instruction brute en texte phonetique fluide pour Aethex Kora AI
    et tout futur modele TTS maison.
    """
    text = raw_text.strip()
    for pattern, replacement in ABIDJAN_PHONETIC_MAP.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)

    # Conversion propre des distances (ex: "350 m" -> "350 mètres", "2.4 km" -> "2,4 kilomètres")
    text = re.sub(r"(\d+)\s*m\b", r"\1 mètres", text)
    text = re.sub(r"(\d+)\.(\d+)\s*km\b", r"\1 virgule \2 kilomètres", text)
    text = re.sub(r"(\d+)\s*km\b", r"\1 kilomètres", text)
    return text
