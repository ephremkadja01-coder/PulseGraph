"""Reusable graph-and-observation route planning for host applications.

Vision detections enter this module only after a caller attaches capture time,
coordinates, and (when available) travel direction. This module map-matches the
observation, discounts old or uncertain reports, and passes soft edge penalties
to the existing graph solver. A confirmed road closure is the only visual event
that can block an edge.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, Mapping, Sequence

import networkx as nx

from pulsegraph.routing.context_engine import predict_speed_multipliers_from_stgcn
from pulsegraph.routing.dynamic_astar import snap_gps_to_directed_node, time_dependent_astar
from pulsegraph.routing.spatial_index import nearest_directed_edge_fast


@dataclass(frozen=True)
class RoadObservation:
    """A road event with the metadata needed to place it on the graph."""

    observation_id: str
    captured_at: datetime
    lat: float
    lon: float
    class_name: str
    confidence: float | None = None
    heading_deg: float | None = None
    confirmed: bool = False

    @classmethod
    def from_detection(
        cls,
        detection: Mapping,
        *,
        observation_id: str,
        captured_at: datetime | str,
        projected_lat: float,
        projected_lon: float,
        heading_deg: float | None = None,
        confirmed: bool = False,
    ) -> "RoadObservation":
        """Create a road event from a detector box and caller-projected GPS.

        ``projected_lat``/``projected_lon`` must identify the detected road
        event, not simply the camera's position. A host app needs calibrated
        camera geometry, depth, or another location source to supply them.
        Generic COCO objects are intentionally not treated as road hazards.
        """
        detected_class = str(detection.get("class", "")).strip().casefold()
        if detected_class in {"pothole", "pothole_damage"}:
            class_name = "pothole_damage"
        elif detected_class == "water_candidate":
            class_name = detected_class
        elif detected_class in {"flood", "accident", "blocked", "road_blocked"}:
            class_name = detected_class
        else:
            raise ValueError(
                f"La classe {detected_class or '(vide)'} ne représente pas un événement routier pris en charge."
            )
        confidence = detection.get("confidence")
        return cls(
            observation_id=observation_id,
            captured_at=_as_datetime(captured_at),
            lat=float(projected_lat),
            lon=float(projected_lon),
            class_name=class_name,
            confidence=None if confidence is None else float(confidence),
            heading_deg=heading_deg,
            confirmed=confirmed,
        )


@dataclass(frozen=True)
class MatchedObservation:
    observation: RoadObservation
    edge: tuple[int, int]
    age_sec: float
    strength: float


_OBSERVATION_WEIGHTS = {
    # A single uncertain image must have little influence on route choice.
    "pothole": 0.06,
    "pothole_damage": 0.06,
    "water_candidate": 0.04,
    "flood": 0.65,
    "accident": 0.75,
    "blocked": 1.00,
    "road_blocked": 1.00,
}
_BLOCKING_CLASSES = {"blocked", "road_blocked"}


def _coordinate(point: Mapping[str, float] | Sequence[float]) -> tuple[float, float]:
    if isinstance(point, Mapping):
        lat, lon = float(point["lat"]), float(point["lon"])
    else:
        if len(point) != 2:
            raise ValueError("Un point doit contenir exactement latitude et longitude.")
        lat, lon = float(point[0]), float(point[1])
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError("Coordonnées GPS hors limites.")
    return lat, lon


def _as_datetime(value: datetime | str) -> datetime:
    if isinstance(value, str):
        try:
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("captured_at doit être une date ISO-8601 valide.") from exc
    if not isinstance(value, datetime):
        raise ValueError("captured_at doit être une date ISO-8601 ou un datetime.")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def coerce_observation(value: RoadObservation | Mapping) -> RoadObservation:
    """Validate a dataclass or JSON-like observation mapping."""
    if isinstance(value, RoadObservation):
        observation = value
    else:
        try:
            observation = RoadObservation(
                observation_id=str(value.get("observation_id", "")),
                captured_at=_as_datetime(value["captured_at"]),
                lat=float(value["lat"]),
                lon=float(value["lon"]),
                class_name=str(value["class_name"]).strip().casefold(),
                confidence=(None if value.get("confidence") is None else float(value["confidence"])),
                heading_deg=(None if value.get("heading_deg") is None else float(value["heading_deg"])),
                confirmed=bool(value.get("confirmed", False)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Observation invalide: {exc}") from exc

    lat, lon = _coordinate((observation.lat, observation.lon))
    if not observation.observation_id.strip():
        raise ValueError("Chaque observation doit avoir un observation_id non vide.")
    class_name = observation.class_name.strip().casefold()
    if class_name not in _OBSERVATION_WEIGHTS:
        raise ValueError(f"Classe d'observation non prise en charge: {class_name or '(vide)'}.")
    confidence = observation.confidence
    if confidence is not None and not 0.0 <= float(confidence) <= 1.0:
        raise ValueError("confidence doit être comprise entre 0 et 1.")
    heading = observation.heading_deg
    if heading is not None and not 0.0 <= float(heading) <= 360.0:
        raise ValueError("heading_deg doit être compris entre 0 et 360.")
    return RoadObservation(
        observation_id=observation.observation_id.strip(),
        captured_at=_as_datetime(observation.captured_at),
        lat=lat,
        lon=lon,
        class_name=class_name,
        confidence=None if confidence is None else float(confidence),
        heading_deg=None if heading is None else float(heading),
        confirmed=bool(observation.confirmed),
    )


class PulseGraphRouter:
    """Plan several routes while fusing supplied road observations into edge costs.

    The route solver is graph-based. The default speed forecast comes from the
    repository's current STGCN/heuristic provider; callers can inject calibrated
    speed multipliers or a provider trained for their own network.
    """

    def __init__(
        self,
        graph: nx.MultiDiGraph,
        *,
        speed_predictor: Callable[..., dict[int, float]] | None = None,
        max_snap_distance_m: float = 100.0,
        observation_half_life_sec: float = 900.0,
        max_vision_penalty: float = 0.50,
        future_clock_skew_sec: float = 120.0,
    ) -> None:
        if not isinstance(graph, nx.MultiDiGraph):
            raise TypeError("graph doit être un networkx.MultiDiGraph dirigé.")
        if max_snap_distance_m <= 0 or observation_half_life_sec <= 0:
            raise ValueError("Les distances et durées doivent être positives.")
        if not 0.0 <= max_vision_penalty <= 2.0:
            raise ValueError("max_vision_penalty doit être compris entre 0 et 2.")
        self.graph = graph
        self.speed_predictor = speed_predictor or predict_speed_multipliers_from_stgcn
        self.max_snap_distance_m = float(max_snap_distance_m)
        self.observation_half_life_sec = float(observation_half_life_sec)
        self.max_vision_penalty = float(max_vision_penalty)
        self.future_clock_skew_sec = float(future_clock_skew_sec)

    def _match_observations(
        self,
        observations: Sequence[RoadObservation | Mapping],
        now: datetime,
    ) -> tuple[list[MatchedObservation], list[dict]]:
        matched: list[MatchedObservation] = []
        ignored: list[dict] = []
        seen_ids: set[str] = set()
        for raw in observations:
            try:
                observation = coerce_observation(raw)
            except (TypeError, ValueError) as exc:
                ignored.append({"observation_id": None, "reason": str(exc)})
                continue
            if observation.observation_id in seen_ids:
                ignored.append({"observation_id": observation.observation_id, "reason": "duplicate_id"})
                continue
            seen_ids.add(observation.observation_id)

            age_sec = (now - observation.captured_at).total_seconds()
            if age_sec < -self.future_clock_skew_sec:
                ignored.append({"observation_id": observation.observation_id, "reason": "timestamp_in_future"})
                continue
            age_sec = max(0.0, age_sec)
            if age_sec > self.observation_half_life_sec * 4.0:
                ignored.append({"observation_id": observation.observation_id, "reason": "expired"})
                continue

            edge, distance_m = nearest_directed_edge_fast(
                self.graph,
                observation.lat,
                observation.lon,
                heading_deg=observation.heading_deg,
            )
            if distance_m > self.max_snap_distance_m:
                ignored.append({"observation_id": observation.observation_id, "reason": "too_far_from_graph"})
                continue

            certainty = observation.confidence
            if certainty is None:
                certainty = 1.0 if observation.confirmed else 0.20
            elif observation.confirmed:
                certainty = max(certainty, 0.80)
            review_factor = 1.0 if observation.confirmed else 0.65
            freshness = 2.0 ** (-age_sec / self.observation_half_life_sec)
            strength = _OBSERVATION_WEIGHTS[observation.class_name] * certainty * review_factor * freshness
            matched.append(MatchedObservation(observation, edge, age_sec, strength))

        return matched, ignored

    def plan_routes(
        self,
        origin: Mapping[str, float] | Sequence[float],
        destination: Mapping[str, float] | Sequence[float],
        *,
        observations: Sequence[RoadObservation | Mapping] = (),
        departure_hour: int = 17,
        weather: str = "clear",
        vehicle_type: str = "car",
        avoid_tolls: bool = False,
        avoid_bad_roads: bool = False,
        speed_multipliers: dict[int, float] | None = None,
        existing_hazard_penalties: Mapping[tuple[int, int], float] | None = None,
        existing_blocked_edges: Sequence[tuple[int, int]] = (),
        max_routes: int = 3,
        now: datetime | None = None,
    ) -> dict:
        """Return distinct route options and an auditable observation-fusion summary."""
        if not 0 <= int(departure_hour) <= 23:
            raise ValueError("departure_hour doit être compris entre 0 et 23.")
        if not 1 <= int(max_routes) <= 3:
            raise ValueError("max_routes doit être compris entre 1 et 3.")
        origin_lat, origin_lon = _coordinate(origin)
        destination_lat, destination_lon = _coordinate(destination)
        source_node = snap_gps_to_directed_node(
            self.graph, origin_lat, origin_lon, max_snap_distance_m=self.max_snap_distance_m
        )
        target_node = snap_gps_to_directed_node(
            self.graph, destination_lat, destination_lon, is_origin=False,
            max_snap_distance_m=self.max_snap_distance_m,
        )
        if source_node == target_node:
            raise ValueError("Le départ et la destination correspondent au même point du graphe.")

        current_time = _as_datetime(now or datetime.now(timezone.utc))
        matched, ignored = self._match_observations(observations, current_time)
        strength_by_edge: dict[tuple[int, int], float] = {}
        ids_by_edge: dict[tuple[int, int], list[str]] = {}
        confirmed_blocks: set[tuple[int, int]] = set()
        for item in matched:
            edge = item.edge
            strength_by_edge[edge] = 1.0 - (1.0 - strength_by_edge.get(edge, 0.0)) * (1.0 - item.strength)
            ids_by_edge.setdefault(edge, []).append(item.observation.observation_id)
            if item.observation.class_name in _BLOCKING_CLASSES and item.observation.confirmed:
                confirmed_blocks.add(edge)
        blocked_edges = {(int(u), int(v)) for u, v in existing_blocked_edges} | confirmed_blocks

        hazard_penalties = {
            (int(u), int(v)): max(1.0, float(multiplier))
            for (u, v), multiplier in (existing_hazard_penalties or {}).items()
        }
        for edge, strength in strength_by_edge.items():
            vision_multiplier = 1.0 + self.max_vision_penalty * strength
            hazard_penalties[edge] = max(hazard_penalties.get(edge, 1.0), vision_multiplier)

        used_speed_provider = speed_multipliers is None
        if used_speed_provider:
            speed_multipliers = self.speed_predictor(
                departure_hour=int(departure_hour), weather=weather
            )

        routes = []
        seen_paths: set[tuple[int, ...]] = set()
        for risk_aversion in (0.0, 0.35, 1.25):
            candidate = time_dependent_astar(
                self.graph,
                source_node,
                target_node,
                speed_multipliers=speed_multipliers,
                blocked_edges=blocked_edges,
                risk_aversion=risk_aversion,
                avoid_tolls=avoid_tolls,
                avoid_bad_roads=avoid_bad_roads,
                weather=weather,
                vehicle_type=vehicle_type,
                hazard_penalties=hazard_penalties,
                departure_hour=int(departure_hour),
            )
            path_key = tuple(candidate["path"])
            if candidate["found"] and path_key not in seen_paths:
                seen_paths.add(path_key)
                route_edges = set(zip(path_key[:-1], path_key[1:]))
                candidate["risk_aversion"] = risk_aversion
                candidate["route_coords"] = [
                    [float(self.graph.nodes[node]["y"]), float(self.graph.nodes[node]["x"])]
                    for node in path_key
                ]
                candidate["vision_observation_ids"] = sorted(
                    observation_id
                    for edge in route_edges
                    for observation_id in ids_by_edge.get(edge, [])
                )
                routes.append(candidate)
            if len(routes) >= max_routes:
                break
        routes.sort(key=lambda route: (route["duration_min"], route["distance_km"]))

        edge_effects = [
            {
                "from_node": edge[0],
                "to_node": edge[1],
                "penalty_multiplier": round(1.0 + self.max_vision_penalty * strength, 3),
                "observation_ids": sorted(ids_by_edge[edge]),
                "blocked": edge in confirmed_blocks,
            }
            for edge, strength in sorted(strength_by_edge.items())
        ]
        return {
            "found": bool(routes),
            "routes": routes,
            "source_node": source_node,
            "target_node": target_node,
            "observation_fusion": {
                "input_count": len(observations),
                "matched_count": len(matched),
                "ignored": ignored,
                "edge_effects": edge_effects,
                "vision_confirmed_blocked_edges": [list(edge) for edge in sorted(confirmed_blocks)],
                "all_blocked_edges": [list(edge) for edge in sorted(blocked_edges)],
            },
            "speed_forecast_source": "repository_provider" if used_speed_provider else "provided",
        }
