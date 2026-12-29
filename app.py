import asyncio
import sys
import hashlib
import html
import json
import unicodedata
import uuid
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import folium
import cv2
import numpy as np
from folium.plugins import LocateControl
import osmnx as ox
import streamlit as st
from streamlit_folium import st_folium

from pulsegraph.routing.abidjan_places import ABIDJAN_DIRECTORY
from pulsegraph.data.live_traffic_fusion import fetch_live_abidjan_weather
from pulsegraph.routing.context_engine import estimate_fuel_and_cost, predict_abidjan_speed_multipliers
from pulsegraph.routing.dynamic_astar import (
    precompute_graph_intelligence,
    snap_gps_to_directed_node,
    time_dependent_astar,
)
from pulsegraph.routing.vrp_optimizer import compute_toll_cost_fcfa
from pulsegraph.routing.realtime_tracker import (
    extract_turn_by_turn_instructions,
    get_live_telemetry_penalties,
)
from pulsegraph.routing.vision_route_optimizer import PulseGraphRouter, RoadObservation
from pulsegraph.vision.incident_store import RoadIncidentStore
from pulsegraph.vision.road_observer import PulseRoadObserver


st.set_page_config(
    page_title="PulseGraph · navigation Abidjan",
    page_icon="🛣️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      :root { --pg-blue:#1769ff; --pg-ink:#14202b; --pg-muted:#667085; --pg-line:#e4eaf1; }
      .block-container {max-width:none; width:100vw; padding:0; margin:0;}
      [data-testid="stHeader"], [data-testid="stToolbar"], footer {display:none !important;}
      div.st-key-pg-floating-panel {position:fixed; z-index:10000; top:16px; left:16px;
        width:min(408px, calc(100vw - 32px)); max-height:calc(100vh - 32px); overflow-y:auto;
        background:rgba(255,255,255,.97); border:1px solid #dfe6ef; border-radius:20px; padding:14px 16px;
        box-shadow:0 16px 44px rgba(15,35,55,.2); color:var(--pg-ink); backdrop-filter:blur(12px);}
      div.st-key-pg-floating-panel::-webkit-scrollbar {width:6px;}
      div.st-key-pg-floating-panel::-webkit-scrollbar-thumb {background:#c8d2de;border-radius:8px;}
      div.st-key-pg-floating-panel label,
      div.st-key-pg-floating-panel [data-testid="stWidgetLabel"] p,
      div.st-key-pg-floating-panel [data-testid="stCaptionContainer"] p,
      div.st-key-pg-floating-panel [data-testid="stMarkdownContainer"] p,
      div.st-key-pg-floating-panel h1, div.st-key-pg-floating-panel h2,
      div.st-key-pg-floating-panel h3 {color:var(--pg-ink) !important; opacity:1 !important;}
      div.st-key-pg-floating-panel [data-testid="stWidgetLabel"] p {font-size:.82rem;font-weight:650;}
      div.st-key-pg-floating-panel [data-baseweb="input"] > div,
      div.st-key-pg-floating-panel [data-baseweb="select"] > div {
        background:#f8fafc !important; border-color:#d8e1eb !important; border-radius:12px !important;
        min-height:44px; box-shadow:none !important;}
      div.st-key-pg-floating-panel input,
      div.st-key-pg-floating-panel [data-baseweb="select"] span {color:var(--pg-ink) !important; opacity:1 !important;}
      div.st-key-pg-floating-panel input::placeholder {color:#8290a1 !important;}
      div.st-key-pg-floating-panel [data-testid="stBaseButton-secondary"] {
        border:1px solid var(--pg-line) !important; border-radius:11px !important; color:#344054 !important;}
      div.st-key-pg-floating-panel button[kind="primary"] {background:var(--pg-blue) !important;
        border-color:var(--pg-blue) !important; color:#fff !important; min-height:46px; border-radius:12px !important;
        font-weight:700 !important; box-shadow:0 5px 14px rgba(23,105,255,.2) !important;}
      div.st-key-pg-floating-panel [data-testid="stBaseButton-primary"] {
        background:var(--pg-blue) !important; border-color:var(--pg-blue) !important; color:#fff !important;
        min-height:46px; border-radius:12px !important; font-weight:700 !important;}
      div.st-key-pg-floating-panel [data-testid="stExpander"] summary,
      div.st-key-pg-floating-panel [data-testid="stExpander"] summary p {
        color:#344054 !important; opacity:1 !important; font-weight:650;}
      [data-baseweb="popover"] [role="option"] {color:var(--pg-ink) !important;}
      div.st-key-pg-floating-panel [data-testid="stExpander"] {
        border:0; background:transparent; margin:0;}
      iframe[title="streamlit_folium.st_folium"] {position:fixed !important; inset:0 !important;
        width:100vw !important; height:100vh !important; min-height:100vh !important;
        z-index:2 !important; border:0 !important;}
      .pg-brand {display:flex; align-items:center; gap:11px; margin:1px 0 8px;}
      .pg-mark {width:42px;height:42px;flex:0 0 42px;border-radius:14px;background:linear-gradient(145deg,#2781ff,#1554d1);color:white;
        display:grid;place-items:center;font-size:23px;font-weight:800;box-shadow:0 5px 12px rgba(23,105,255,.2);}
      .pg-brand-name {font-size:1.42rem;font-weight:780;letter-spacing:-.045em;color:var(--pg-ink);line-height:1.1;}
      .pg-brand-sub {color:var(--pg-muted);font-size:.84rem;margin-top:3px;}
      .pg-kicker {font-size:.72rem;font-weight:750;letter-spacing:.09em;text-transform:uppercase;color:#6b7a8c;margin:10px 0 5px;}
      .pg-route-card {border:1px solid #dce8f7;background:linear-gradient(135deg,#f3f8ff,#fff);border-radius:15px;
        padding:13px 14px;margin:8px 0 10px;}
      .pg-route-title {font-size:.72rem;text-transform:uppercase;letter-spacing:.07em;color:#64748b;font-weight:750;}
      .pg-route-values {display:flex;align-items:baseline;gap:7px;margin-top:3px;color:#14202b;}
      .pg-route-time {font-size:1.45rem;font-weight:800;letter-spacing:-.04em;}
      .pg-route-distance {font-size:.94rem;font-weight:650;color:#526174;}
      .pg-route-note {font-size:.78rem;color:#64748b;margin-top:3px;}
      .pg-empty {border:1px dashed #ccd7e3;border-radius:13px;padding:12px 13px;color:#59697b;font-size:.86rem;margin:8px 0;}
      .pg-map-chip {position:fixed;z-index:4;right:16px;top:16px;background:rgba(255,255,255,.94);border:1px solid #e1e7ef;
        border-radius:999px;padding:8px 12px;color:#344054;font:600 12px system-ui;box-shadow:0 4px 16px rgba(16,24,40,.12);}
      @media (max-width: 700px) {
        div.st-key-pg-floating-panel {top:8px; left:8px; width:min(390px, calc(100vw - 16px));
          max-height:min(76vh, 700px); padding:11px 12px; border-radius:17px;}
        .pg-brand {margin:0 0 5px;}
        .pg-mark {width:36px;height:36px;flex-basis:36px;border-radius:12px;font-size:19px;}
        .pg-brand-name {font-size:1.2rem;}
        .pg-brand-sub {font-size:.77rem;}
        .pg-map-chip {right:10px;top:auto;bottom:14px;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Chargement du graphe routier d'Abidjan…")
def load_graph():
    compressed_path = Path("data/interim/abidjan_strongly_connected.graphml.gz")
    graph_path = Path("data/interim/abidjan_strongly_connected.graphml")
    if compressed_path.is_file():
        graph_path = compressed_path
    if not graph_path.is_file():
        raise FileNotFoundError("Graphe routier absent dans data/interim/.")
    graph = ox.load_graphml(graph_path)
    return precompute_graph_intelligence(graph)


@st.cache_data(show_spinner="Calcul de l'itinéraire…", max_entries=64)
def calculate_route(
    source_node: int,
    target_node: int,
    departure_hour: int,
    weather: str,
    vehicle_type: str,
    avoid_bad_roads: bool,
    avoid_tolls: bool,
    live_penalties: tuple,
    confirmed_blocked_edges: tuple,
    risk_aversion: float = 0.25,
):
    return time_dependent_astar(
        GRAPH,
        source=source_node,
        target=target_node,
        speed_multipliers=predict_abidjan_speed_multipliers(
            departure_hour=departure_hour,
            weather=weather,
        ),
        blocked_edges=set(confirmed_blocked_edges),
        risk_aversion=risk_aversion,
        avoid_tolls=avoid_tolls,
        avoid_bad_roads=avoid_bad_roads,
        weather=weather,
        vehicle_type=vehicle_type,
        hazard_penalties=dict(live_penalties),
        departure_hour=departure_hour,
    )


GRAPH = load_graph()


@st.cache_data(show_spinner=False, ttl=600)
def get_current_abidjan_weather() -> dict:
    try:
        return asyncio.run(fetch_live_abidjan_weather())
    except Exception:
        return {"weather": "unknown", "available": False}


def estimated_route_cost(route: dict, vehicle_type: str) -> int:
    fuel = estimate_fuel_and_cost(route["distance_km"], route["duration_min"], vehicle_type)
    tolls, _ = compute_toll_cost_fcfa(GRAPH, route["path"], vehicle_type)
    return fuel["fuel_cost_fcfa"] + tolls


@st.cache_resource
def get_incident_store():
    return RoadIncidentStore()


@st.cache_resource(show_spinner="Chargement des modèles de vision…")
def get_road_observer():
    return PulseRoadObserver()


@st.cache_resource
def get_vision_router(_graph):
    return PulseGraphRouter(_graph)


def _normalise_search_text(value: str) -> str:
    decomposed = unicodedata.normalize("NFKD", value.casefold())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


@st.cache_resource(show_spinner="Préparation de la recherche des rues et carrefours…")
def build_search_catalog(_graph):
    """Index every named road and named junction in the local Abidjan graph."""
    entries = []
    for place in ABIDJAN_DIRECTORY:
        label = f"{place['name']} · {place['commune']}"
        entries.append({
            "id": f"place:{place['id']}", "name": place["name"],
            "label": label, "kind": "Lieu", "lat": place["lat"], "lon": place["lon"],
            "search": _normalise_search_text(
                f"{place['name']} {place['commune']} {place.get('tags', '')}"
            ),
            "normal_name": _normalise_search_text(place["name"]),
        })

    road_points = {}
    for u, v, data in _graph.edges(data=True):
        raw_names = data.get("name", [])
        names = raw_names if isinstance(raw_names, (list, tuple, set)) else [raw_names]
        length = float(data.get("length", 0.0) or 0.0)
        # Use an actual road node as the search destination so map matching is reliable.
        node = u
        for raw_name in names:
            if raw_name is None:
                continue
            name = str(raw_name).strip()
            if not name:
                continue
            road_key = _normalise_search_text(name)
            current = road_points.get(road_key)
            if current is None or length > current[0]:
                road_points[road_key] = (length, node, name)

    for _, (_, node, name) in road_points.items():
        lat, lon = float(_graph.nodes[node]["y"]), float(_graph.nodes[node]["x"])
        entries.append({
            "id": f"road:{_normalise_search_text(name)}", "name": name,
            "label": f"{name} · Rue / route", "kind": "Rue / route",
            "lat": lat, "lon": lon,
            "search": _normalise_search_text(f"{name} rue route boulevard avenue"),
            "normal_name": _normalise_search_text(name),
        })

    seen_junctions = set()
    for node in _graph.nodes:
        if _graph.in_degree(node) + _graph.out_degree(node) < 3:
            continue
        road_names = set()
        incident = list(_graph.edges(node, data=True)) + list(_graph.in_edges(node, data=True))
        for _, _, data in incident:
            raw_names = data.get("name", [])
            names = raw_names if isinstance(raw_names, (list, tuple, set)) else [raw_names]
            road_names.update(
                str(name).strip() for name in names
                if name is not None and str(name).strip()
            )
        if len(road_names) < 2:
            continue
        ordered_names = sorted(road_names, key=_normalise_search_text)
        lat, lon = float(_graph.nodes[node]["y"]), float(_graph.nodes[node]["x"])
        dedupe_key = (tuple(_normalise_search_text(name) for name in ordered_names[:2]), round(lat, 4), round(lon, 4))
        if dedupe_key in seen_junctions:
            continue
        seen_junctions.add(dedupe_key)
        intersection_name = f"Carrefour {ordered_names[0]} × {ordered_names[1]}"
        entries.append({
            "id": f"junction:{node}", "name": intersection_name,
            "label": f"{intersection_name} · Carrefour", "kind": "Carrefour",
            "lat": lat, "lon": lon,
            "search": _normalise_search_text(
                f"{intersection_name} carrefour intersection {' '.join(ordered_names)}"
            ),
            "normal_name": _normalise_search_text(intersection_name),
        })
    road_count = sum(entry["kind"] == "Rue / route" for entry in entries)
    junction_count = sum(entry["kind"] == "Carrefour" for entry in entries)
    return entries, road_count, junction_count


def search_catalog(query: str, catalog: list[dict], limit: int = 10) -> list[dict]:
    normal_query = _normalise_search_text(query).strip()
    if not normal_query:
        return catalog[:limit]
    tokens = normal_query.split()
    matches = []
    for entry in catalog:
        name = entry["normal_name"]
        searchable = entry["search"]
        score = 0
        if normal_query in name:
            score += 40
        elif normal_query in searchable:
            score += 20
        for token in tokens:
            if token in name:
                score += 10
            elif token in searchable:
                score += 3
        if score:
            matches.append((score, entry["kind"] == "Lieu", entry["label"].casefold(), entry))
    matches.sort(key=lambda item: (-item[0], not item[1], item[2]))
    return [item[3] for item in matches[:limit]]


SEARCH_CATALOG, SEARCH_ROAD_COUNT, SEARCH_JUNCTION_COUNT = build_search_catalog(GRAPH)


if "confirmed_blocked_edges" not in st.session_state:
    st.session_state.confirmed_blocked_edges = set()
if "origin_query" not in st.session_state:
    st.session_state.origin_query = "Plateau"
if "destination_query" not in st.session_state:
    st.session_state.destination_query = "Cocody"


def swap_places():
    st.session_state.origin_query, st.session_state.destination_query = (
        st.session_state.destination_query,
        st.session_state.origin_query,
    )
    st.session_state.origin_choice, st.session_state.destination_choice = (
        st.session_state.destination_choice,
        st.session_state.origin_choice,
    )


with st.container(key="pg-floating-panel"):
    with st.expander("Planifier un trajet", expanded=True, key="pg-route-panel", on_change="rerun"):
        st.markdown(
            '<div class="pg-brand"><div class="pg-mark">P</div><div>'
            '<div class="pg-brand-name">PulseGraph</div>'
            '<div class="pg-brand-sub">Vos trajets à Abidjan, en un coup d’œil</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="pg-kicker">Votre trajet</div>', unsafe_allow_html=True)

        st.text_input("Départ", key="origin_query", placeholder="Quartier, rue ou carrefour…")
        origin_matches = search_catalog(st.session_state.origin_query, SEARCH_CATALOG)
        if origin_matches:
            origin_ids = [entry["id"] for entry in origin_matches]
            if st.session_state.get("origin_choice") not in origin_ids:
                best = next((entry for entry in origin_matches if entry["kind"] == "Lieu"), origin_matches[0])
                st.session_state.origin_choice = best["id"]
            origin_choice = st.selectbox(
                "Choisir le point de départ", origin_ids,
                format_func=lambda value: next(entry["label"] for entry in origin_matches if entry["id"] == value),
                key="origin_choice", label_visibility="collapsed",
            )
            origin = next(entry for entry in origin_matches if entry["id"] == origin_choice)
        else:
            origin = SEARCH_CATALOG[0]
            st.caption("Départ introuvable. Essaie un quartier ou le nom d’une rue.")

        st.text_input("Destination", key="destination_query", placeholder="Où souhaitez-vous aller ?")
        destination_matches = search_catalog(st.session_state.destination_query, SEARCH_CATALOG)
        if destination_matches:
            destination_ids = [entry["id"] for entry in destination_matches]
            if st.session_state.get("destination_choice") not in destination_ids:
                best = next((entry for entry in destination_matches if entry["kind"] == "Lieu"), destination_matches[0])
                st.session_state.destination_choice = best["id"]
            destination_choice = st.selectbox(
                "Choisir la destination", destination_ids,
                format_func=lambda value: next(entry["label"] for entry in destination_matches if entry["id"] == value),
                key="destination_choice", label_visibility="collapsed",
            )
            destination = next(entry for entry in destination_matches if entry["id"] == destination_choice)
        else:
            destination = SEARCH_CATALOG[0]
            st.caption("Destination introuvable. Essaie un autre nom ou une commune.")

        swap_col, search_hint_col = st.columns([1, 1.45], vertical_alignment="center")
        with swap_col:
            st.button("⇅ Inverser", help="Échanger le départ et la destination", on_click=swap_places, use_container_width=True)
        with search_hint_col:
            st.caption(f"{SEARCH_ROAD_COUNT:,} rues · {SEARCH_JUNCTION_COUNT:,} carrefours")

        with st.expander("Préférences du trajet", expanded=False):
            vehicle_type = st.radio(
                "Je me déplace en", ["car", "moto"],
                format_func=lambda value: "Voiture" if value == "car" else "Moto",
                horizontal=True,
            )
            weather_choice = st.selectbox(
                "Conditions météo", ["auto", "clear", "light_rain", "heavy_rain"],
                format_func={"auto": "Automatique · météo actuelle", "clear": "Temps sec", "light_rain": "Pluie", "heavy_rain": "Forte pluie"}.get,
            )
            live_weather = get_current_abidjan_weather() if weather_choice == "auto" else None
            weather = (
                live_weather.get("weather", "unknown")
                if live_weather and live_weather.get("available") else
                weather_choice if weather_choice != "auto" else "clear"
            )
            if live_weather and live_weather.get("available"):
                st.caption(
                    f"Météo actuelle : {live_weather['rain_mm']:.1f} mm de pluie · "
                    f"{live_weather['temp_c']:.0f} °C (mise à jour toutes les 10 min)."
                )
            elif weather_choice == "auto":
                st.caption("Météo indisponible; estimation météo sèche utilisée jusqu’au prochain accès réseau.")
            departure_hour = st.slider("Heure de départ", 0, 23, 17, format="%d h")
            avoid_bad_roads = st.checkbox("Privilégier les routes en meilleur état", value=False)
            avoid_tolls = st.checkbox("Éviter les péages pour réduire le coût", value=False)
            route_priority = st.radio(
                "Classer les options par", ["time", "cost"],
                format_func={"time": "Arrivée plus rapide", "cost": "Coût estimé plus bas"}.get,
                horizontal=True,
            )

        incident_store = get_incident_store()
        active_observations = incident_store.snapshot()
        with st.expander(f"Signaler un danger · {len(active_observations)} actif(s)", expanded=False):
            st.caption(
                "Analyse une photo, puis indique le point de chaussée concerné. "
                "Le signalement n’influence les trajets qu’après confirmation."
            )
            camera_image = st.camera_input("Prendre une photo", key="vision_camera")
            uploaded_image = st.file_uploader(
                "Ou choisir une image", type=["jpg", "jpeg", "png", "webp"], key="vision_upload"
            )
            image_file = camera_image or uploaded_image
            if image_file is not None:
                image_bytes = np.frombuffer(image_file.getvalue(), dtype=np.uint8)
                image_hash = hashlib.sha256(image_bytes).hexdigest()
                image_bgr = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)
                if image_bgr is None:
                    st.error("Impossible de lire cette image. Essaie un fichier JPG ou PNG.")
                elif st.button("Analyser la photo", key="vision_analyze"):
                    try:
                        with st.spinner("Analyse des dégâts et du trafic…"):
                            st.session_state.vision_result = get_road_observer().analyze_frame(image_bgr)
                            st.session_state.vision_result_image_hash = image_hash
                    except (RuntimeError, ValueError, OSError) as exc:
                        st.error(f"L’analyse a échoué : {exc}")
                vision_result = st.session_state.get("vision_result")
                if (
                    vision_result is not None
                    and image_bgr is not None
                    and st.session_state.get("vision_result_image_hash") == image_hash
                ):
                    st.image(vision_result["annotated_rgb"], caption="Résultat de l’analyse", use_container_width=True)
                    counts = vision_result["counts"]
                    st.caption(
                        f"Nids-de-poule candidats : {counts['pothole']} · "
                        f"zones couleur eau à vérifier : {counts['water_candidate']} · "
                        f"véhicules vus : {counts['car'] + counts['motorcycle'] + counts['bus'] + counts['truck']}"
                    )
                    candidate_classes = []
                    if counts["pothole"]:
                        candidate_classes.append("pothole_damage")
                    if counts["water_candidate"]:
                        candidate_classes.append("water_candidate")
                    candidate_classes.extend(["flood", "accident", "road_blocked"])
                    incident_class = st.selectbox(
                        "Type de danger à confirmer", candidate_classes,
                        format_func={
                            "pothole_damage": "Nid-de-poule",
                            "water_candidate": "Zone d’eau à vérifier",
                            "flood": "Inondation constatée",
                            "accident": "Accident constaté",
                            "road_blocked": "Route bloquée / fermée",
                        }.get,
                        key="vision_incident_class",
                    )
                    st.caption("Pour les types constatés manuellement, vérifie la situation sur place.")
                    lat_col, lon_col, heading_col = st.columns(3)
                    with lat_col:
                        incident_lat = st.number_input(
                            "Latitude du danger", min_value=-90.0, max_value=90.0,
                            value=float(origin["lat"]), format="%.6f", key="vision_incident_lat",
                        )
                    with lon_col:
                        incident_lon = st.number_input(
                            "Longitude du danger", min_value=-180.0, max_value=180.0,
                            value=float(origin["lon"]), format="%.6f", key="vision_incident_lon",
                        )
                    with heading_col:
                        incident_heading = st.number_input(
                            "Direction ° (facultatif)", min_value=0, max_value=360,
                            value=0, step=5, key="vision_incident_heading",
                        )
                    if st.button("Confirmer et partager le signalement", key="vision_confirm", type="primary"):
                        try:
                            detection = next(
                                (item for item in vision_result["detections"] if item["class"] == incident_class),
                                {"class": incident_class, "confidence": None},
                            )
                            observation_id = str(uuid.uuid4())
                            observation = RoadObservation.from_detection(
                                detection,
                                observation_id=observation_id,
                                captured_at=datetime.now(timezone.utc),
                                projected_lat=incident_lat,
                                projected_lon=incident_lon,
                                heading_deg=float(incident_heading) if incident_heading else None,
                                confirmed=True,
                            )
                            incident_store.add(observation)
                            st.session_state.setdefault("vision_report_ids", []).append(observation_id)
                            st.session_state.vision_result = None
                            st.success("Signalement confirmé. Les prochains calculs en tiendront compte.")
                        except ValueError as exc:
                            st.error(str(exc))
            elif st.session_state.get("vision_result") is not None:
                st.session_state.vision_result = None

            my_report_ids = set(st.session_state.get("vision_report_ids", []))
            my_active_reports = [item for item in active_observations if item.observation_id in my_report_ids]
            if my_active_reports:
                latest = my_active_reports[-1]
                st.caption(
                    f"Dernier signalement partagé : {latest.class_name.replace('_', ' ')} · "
                    f"{latest.captured_at.astimezone().strftime('%H:%M')}"
                )
                if st.button("Retirer mon dernier signalement", key="vision_remove_latest"):
                    incident_store.remove(latest.observation_id)
                    st.session_state.vision_report_ids.remove(latest.observation_id)
                    st.rerun()

        valid_search = bool(origin_matches and destination_matches)
        if st.button(
            "Voir les itinéraires", type="primary", use_container_width=True,
            disabled=not valid_search,
            help="Renseigne un départ et une destination pour lancer le calcul.",
        ):
            try:
                source_node = snap_gps_to_directed_node(GRAPH, origin["lat"], origin["lon"])
                target_node = snap_gps_to_directed_node(GRAPH, destination["lat"], destination["lon"])
                current_penalties = get_live_telemetry_penalties(GRAPH)
                current_observations = incident_store.snapshot()
                request_key = (
                    source_node, target_node, departure_hour, weather, vehicle_type, avoid_bad_roads, avoid_tolls,
                    tuple(sorted(current_penalties.items())),
                    tuple(sorted(st.session_state.confirmed_blocked_edges)),
                    current_observations,
                )
                generated_routes = []
                seen_paths = set()
                with st.spinner("On compare les itinéraires disponibles…"):
                    if current_observations:
                        fused = get_vision_router(GRAPH).plan_routes(
                            (origin["lat"], origin["lon"]),
                            (destination["lat"], destination["lon"]),
                            observations=current_observations,
                            departure_hour=departure_hour,
                            weather=weather,
                            vehicle_type=vehicle_type,
                            avoid_bad_roads=avoid_bad_roads,
                            avoid_tolls=avoid_tolls,
                            speed_multipliers=predict_abidjan_speed_multipliers(
                                departure_hour=departure_hour, weather=weather
                            ),
                            existing_hazard_penalties=current_penalties,
                            existing_blocked_edges=tuple(st.session_state.confirmed_blocked_edges),
                        )
                        for candidate in fused["routes"]:
                            candidate_path = tuple(candidate["path"])
                            if candidate_path not in seen_paths:
                                seen_paths.add(candidate_path)
                                generated_routes.append(candidate)
                        st.session_state.route_fusion_summary = fused["observation_fusion"]
                    else:
                        for risk_aversion in (0.0, 0.25, 1.5):
                            candidate = calculate_route(*request_key[:-1], risk_aversion)
                            candidate_path = tuple(candidate["path"])
                            if candidate["found"] and candidate_path not in seen_paths:
                                seen_paths.add(candidate_path)
                                generated_routes.append(candidate)
                        st.session_state.route_fusion_summary = None
                generated_routes.sort(key=lambda candidate: candidate["duration_min"])
                st.session_state.route_request_key = request_key
                st.session_state.route_candidates = generated_routes
                st.session_state.route_choice = 0
            except ValueError as exc:
                st.session_state.route_request_key = None
                st.session_state.route_candidates = []
                st.error(str(exc))

        live_penalties = get_live_telemetry_penalties(GRAPH)
        live_observations = incident_store.snapshot()
        if valid_search:
            try:
                request_key = (
                    snap_gps_to_directed_node(GRAPH, origin["lat"], origin["lon"]),
                    snap_gps_to_directed_node(GRAPH, destination["lat"], destination["lon"]),
                    departure_hour, weather, vehicle_type, avoid_bad_roads, avoid_tolls,
                    tuple(sorted(live_penalties.items())),
                    tuple(sorted(st.session_state.confirmed_blocked_edges)),
                    live_observations,
                )
            except ValueError:
                request_key = None
            route_candidates = (
                st.session_state.get("route_candidates", [])
                if st.session_state.get("route_request_key") == request_key else []
            )
            if route_priority == "cost":
                route_candidates = sorted(
                    route_candidates, key=lambda candidate: estimated_route_cost(candidate, vehicle_type)
                )
            else:
                route_candidates = sorted(route_candidates, key=lambda candidate: candidate["duration_min"])
        else:
            request_key = None
            route_candidates = []

        route = route_candidates[0] if route_candidates else {
            "found": False, "path": [], "duration_min": float("inf"), "distance_km": 0.0,
        }
        if len(route_candidates) > 1:
            st.markdown('<div class="pg-kicker">Choisir un itinéraire</div>', unsafe_allow_html=True)
            candidate_ids = list(range(len(route_candidates)))
            if st.session_state.get("route_choice") not in candidate_ids:
                st.session_state.route_choice = candidate_ids[0]
            selected_candidate = st.radio(
                "Options disponibles", candidate_ids,
                format_func=lambda index: (
                    f"Option {index + 1}  ·  {route_candidates[index]['duration_min']} min  ·  "
                    f"{route_candidates[index]['distance_km']} km  ·  "
                    f"{estimated_route_cost(route_candidates[index], vehicle_type):,} FCFA estimés"
                ),
                key="route_choice", label_visibility="collapsed",
            )
            route = route_candidates[selected_candidate]
        if route["found"]:
            fuel_estimate = estimate_fuel_and_cost(
                route["distance_km"], route["duration_min"], vehicle_type
            )
            toll_cost, tolls_crossed = compute_toll_cost_fcfa(GRAPH, route["path"], vehicle_type)
            estimated_trip_cost = fuel_estimate["fuel_cost_fcfa"] + toll_cost
            st.markdown(
                '<div class="pg-route-card">'
                '<div class="pg-route-title">Itinéraire sélectionné</div>'
                f'<div class="pg-route-values"><span class="pg-route-time">{route["duration_min"]} min</span>'
                f'<span class="pg-route-distance">· {route["distance_km"]} km</span></div>'
                f'<div class="pg-route-note">Carburant estimé : {fuel_estimate["fuel_cost_fcfa"]:,} FCFA'
                f' · Péages : {toll_cost:,} FCFA · Total estimé : {estimated_trip_cost:,} FCFA</div>'
                f'<div class="pg-route-note">Durée estimée selon les options choisies'
                f'{" · " + ", ".join(tolls_crossed) if tolls_crossed else ""}</div></div>',
                unsafe_allow_html=True,
            )
            directions = extract_turn_by_turn_instructions(GRAPH, route["path"])
            fusion_summary = st.session_state.get("route_fusion_summary")
            if fusion_summary and fusion_summary.get("matched_count", 0):
                st.caption(
                    f"Itinéraire ajusté avec {fusion_summary['matched_count']} signalement(s) routier(s) confirmé(s)."
                )
            with st.expander("Consignes du trajet", expanded=False):
                voice_text = ". ".join(
                    f"{step['instruction']}. Après environ {step['distance_m']} mètres"
                    for step in directions
                )
                safe_voice_text = json.dumps(voice_text, ensure_ascii=False).replace("</", "<\\/")
                st.iframe(
                    f"""<button id="speak" style="border:0;border-radius:11px;background:#1769ff;color:#fff;
                    padding:11px 15px;font:650 14px system-ui;cursor:pointer">▶ Écouter les consignes</button>
                    <span id="state" style="margin-left:10px;font:13px system-ui;color:#667085">Lecture sur demande</span>
                    <script>
                    const text={safe_voice_text};
                    document.getElementById('speak').onclick=()=>{{
                      if(!('speechSynthesis' in window)){{document.getElementById('state').textContent='Audio indisponible';return;}}
                      window.speechSynthesis.cancel();const msg=new SpeechSynthesisUtterance(text);msg.lang='fr-FR';
                      msg.onstart=()=>document.getElementById('state').textContent='Lecture en cours';
                      msg.onend=()=>document.getElementById('state').textContent='Lecture terminée';window.speechSynthesis.speak(msg);
                    }};
                    </script>""",
                    height=58,
                )
                st.text_area("Texte du guidage", value=voice_text, height=110, disabled=True, key="route_voice_transcript")
        elif st.session_state.get("route_request_key") == request_key and request_key is not None:
            st.warning("Aucun itinéraire trouvé. Essaie un autre point ou modifie les préférences.")
        else:
            st.markdown(
                '<div class="pg-empty">Choisis un départ et une destination, puis touche '
                '<strong>Voir les itinéraires</strong> pour comparer les trajets.</div>',
                unsafe_allow_html=True,
            )

map_center = [(origin["lat"] + destination["lat"]) / 2, (origin["lon"] + destination["lon"]) / 2]
map_object = folium.Map(location=map_center, zoom_start=12, tiles="OpenStreetMap", control_scale=True)
if route["found"] and len(route["path"]) >= 2:
    route_coordinates = [
        (float(GRAPH.nodes[node]["y"]), float(GRAPH.nodes[node]["x"]))
        for node in route["path"]
    ]
    folium.PolyLine(route_coordinates, color="#1677ff", weight=7, opacity=0.95).add_to(map_object)
folium.Marker(
    [origin["lat"], origin["lon"]], tooltip=f"Départ · {origin['name']}",
    icon=folium.Icon(color="green", icon="play"),
).add_to(map_object)
folium.Marker(
    [destination["lat"], destination["lon"]], tooltip=f"Arrivée · {destination['name']}",
    icon=folium.Icon(color="blue", icon="flag"),
).add_to(map_object)
if route["found"] and route["path"]:
    map_object.fit_bounds([
        [float(GRAPH.nodes[node]["y"]), float(GRAPH.nodes[node]["x"])]
        for node in route["path"]
    ])
else:
    map_object.fit_bounds([[origin["lat"], origin["lon"]], [destination["lat"], destination["lon"]]])
LocateControl(
    position="topright",
    strings={"title": "Me recentrer sur ma position", "popup": "Position actuelle"},
    locateOptions={"enableHighAccuracy": True, "maxZoom": 17},
).add_to(map_object)

st_folium(
    map_object,
    key="pulsegraph_fullscreen_map",
    height=1000,
    use_container_width=True,
    returned_objects=[],
)
map_label = "Itinéraire affiché" if route["found"] else "Carte d’Abidjan"
st.markdown(f'<div class="pg-map-chip">📍 {map_label}</div>', unsafe_allow_html=True)
