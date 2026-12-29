"""Thread-safe, process-local storage for driver-confirmed visual road incidents."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from threading import RLock

from pulsegraph.routing.vision_route_optimizer import RoadObservation, coerce_observation


class RoadIncidentStore:
    """Share recent confirmed reports across Streamlit sessions in one process."""

    def __init__(self, max_age_sec: float = 3600.0, max_entries: int = 5000) -> None:
        if max_age_sec <= 0 or max_entries <= 0:
            raise ValueError("max_age_sec et max_entries doivent être positifs.")
        self.max_age = timedelta(seconds=float(max_age_sec))
        self.max_entries = int(max_entries)
        self._lock = RLock()
        self._items: dict[str, RoadObservation] = {}

    def _prune_locked(self, now: datetime) -> None:
        cutoff = now - self.max_age
        expired = [key for key, item in self._items.items() if item.captured_at < cutoff]
        for key in expired:
            del self._items[key]

    def add(self, value: RoadObservation) -> RoadObservation:
        observation = coerce_observation(value)
        if not observation.confirmed:
            raise ValueError("Seuls les signalements confirmés par un conducteur sont partagés.")
        now = datetime.now(timezone.utc)
        with self._lock:
            self._prune_locked(now)
            self._items[observation.observation_id] = observation
            if len(self._items) > self.max_entries:
                oldest_ids = sorted(
                    self._items,
                    key=lambda observation_id: self._items[observation_id].captured_at,
                )[: len(self._items) - self.max_entries]
                for observation_id in oldest_ids:
                    del self._items[observation_id]
        return observation

    def snapshot(self, now: datetime | None = None) -> tuple[RoadObservation, ...]:
        current_time = now or datetime.now(timezone.utc)
        if current_time.tzinfo is None:
            current_time = current_time.replace(tzinfo=timezone.utc)
        current_time = current_time.astimezone(timezone.utc)
        with self._lock:
            self._prune_locked(current_time)
            return tuple(
                sorted(self._items.values(), key=lambda item: (item.captured_at, item.observation_id))
            )

    def remove(self, observation_id: str) -> bool:
        with self._lock:
            return self._items.pop(str(observation_id), None) is not None
