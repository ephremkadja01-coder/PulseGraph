from pulsegraph.voice.phonetics import normalize_abidjan_voice_text
import os
import hashlib
import httpx

AETHEX_API_KEY = os.getenv("AETHEX_API_KEY", "")
AETHEX_BASE_URL = os.getenv("AETHEX_BASE_URL", "https://aethexai.com")
VOICE_PROVIDER = os.getenv("VOICE_PROVIDER", "aethex_kora")  # Pret pour bascule future vers 'custom_model'

# Cache audio en memoire pour eviter les appels redondants sur les memes instructions
AUDIO_CACHE: dict[str, bytes] = {}


async def synthesize_navigation_voice(
    text: str,
    voice_id: str = "kora-fr-west-africa",
    language: str = "fr",
) -> dict:
    """
    Synthetise une instruction de navigation routiere via Aethex Kora Speak TTS
    (avec fallback propre vers la synthese locale si aucune cle API n'est configuree).
    """
    clean_text = normalize_abidjan_voice_text(text)
    if not clean_text:
        return {"provider": "none", "audio_bytes": None, "fallback_text": ""}

    cache_key = hashlib.sha256(f"{VOICE_PROVIDER}:{voice_id}:{clean_text}".encode()).hexdigest()
    if cache_key in AUDIO_CACHE:
        return {
            "provider": VOICE_PROVIDER,
            "cached": True,
            "audio_bytes": AUDIO_CACHE[cache_key],
            "content_type": "audio/mpeg",
            "fallback_text": clean_text,
        }

    if VOICE_PROVIDER == "aethex_kora" and AETHEX_API_KEY:
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(
                    f"{AETHEX_BASE_URL}/audio/speech",
                    headers={
                        "Authorization": f"Bearer {AETHEX_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": "kora-2-speak",
                        "voice": voice_id,
                        "language": language,
                        "input": clean_text,
                    },
                )
                if resp.status_code == 200 and resp.content:
                    if len(AUDIO_CACHE) < 256:
                        AUDIO_CACHE[cache_key] = resp.content
                    return {
                        "provider": "aethex_kora",
                        "cached": False,
                        "audio_bytes": resp.content,
                        "content_type": "audio/mpeg",
                        "fallback_text": clean_text,
                    }
        except Exception:
            pass

    # Fallback transparent si la cle AETHEX_API_KEY n'est pas encore renseignee
    return {
        "provider": "client_fallback",
        "cached": False,
        "audio_bytes": None,
        "fallback_text": clean_text,
    }
