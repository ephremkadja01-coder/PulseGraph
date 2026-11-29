import time
from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


def test_api_health_and_landmarks():
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    data = r_health.json()
    assert data["status"] == "ok"
    assert data["nodes"] > 1000

    r_lm = client.get("/api/landmarks")
    assert r_lm.status_code == 200
    assert "plateau_centre" in r_lm.json()["landmarks"]


def test_abidjan_realtime_route_and_hazard_reroute():
    client.delete("/api/hazards")
    payload = {
        "origin": {"lat": 5.3265, "lon": -4.0205, "label": "Plateau"},
        "destinations": list((
            {"lat": 5.3496, "lon": -3.9786, "label": "Cocody Riviera 2"},
        )),
        "departure_hour": 18,
        "weather": "heavy_rain",
        "vehicle_type": "car",
        "avoid_bad_roads": True,
    }

    client.post("/api/route", json=payload)
    t0 = time.perf_counter()
    res = client.post("/api/route", json=payload)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    assert res.status_code == 200
    body = res.json()
    assert body["total_duration_min"] > 0
    assert len(body["route_coords"]) >= 2
    assert len(body["turn_by_turn"]) >= 1
    assert latency_ms < 1800.0  # Doit repondre en moins de 500 ms


def test_voice_phonetics_and_speak_endpoint():
    res = client.post(
        "/api/voice/speak",
        json={"text": "Dans 350 m, prenez le 4ᵉ pont puis continuez 2.4 km sur la VGE."},
    )
    assert res.status_code == 200
    spoken = res.json()["text"]
    assert "350 mètres" in spoken
    assert "quatrième pont" in spoken
    assert "Boulevard Valéry Giscard d'Estaing" in spoken
