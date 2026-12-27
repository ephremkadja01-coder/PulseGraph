"""Route planning and graph/vision observation fusion."""

__all__ = ["PulseGraphRouter", "RoadObservation"]


def __getattr__(name: str):
    if name in __all__:
        from pulsegraph.routing.vision_route_optimizer import PulseGraphRouter, RoadObservation

        return {"PulseGraphRouter": PulseGraphRouter, "RoadObservation": RoadObservation}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
