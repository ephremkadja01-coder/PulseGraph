# PulseGraph Route Intelligence

## Product objective

PulseGraph is intended to be a reusable route-optimization component for applications. It combines graph search with machine-learning and computer-vision evidence so a host application can rank routes by expected travel time and road conditions, and explain why an alternative may be preferable.

The Streamlit map is a reference client. A user should also be able to integrate the engine into a delivery, fleet, mobility, or navigation application through a stable Python package or service API.

## Target data flow

```mermaid
flowchart LR
    IMAGE[Camera frame] --> DETECT[Vision detector]
    GPS[Capture time and GPS] --> MATCH[Map matching]
    HEADING[Heading and camera calibration] --> MATCH
    DETECT --> MATCH
    MATCH --> EVENT[Validated road-edge observation]
    HISTORY[Travel-time history and probes] --> COST[Edge travel-time model]
    EVENT --> COST
    GRAPH[Directed road graph] --> COST
    COST --> ROUTE[Time-dependent graph search]
    TRIP[Origin, destination, departure, vehicle] --> ROUTE
    ROUTE --> OUT[Ranked routes, ETA, and reasons]
    OUT --> CLIENT[Developer's application]
```

## Runtime contract

### Trip request

A route request should contain:

- A directed road graph or a supported adapter for the host application's graph.
- Origin and destination coordinates or graph node identifiers.
- Departure time and optional vehicle or road constraints.
- Optional, time-stamped road observations and traffic probes.

### Road observation

An image box alone is not a route event. Before it can affect an edge cost, an observation should carry or be joined with:

| Field | Purpose |
| --- | --- |
| `captured_at` | Age and expiry of the observation |
| `lat`, `lon` | Map matching to a road location |
| `heading_deg` | Select a plausible directed carriageway |
| `class` | Such as pothole candidate, blocked lane, or water candidate |
| `confidence` | Model confidence, when available |
| `source` | Camera/device or trusted reporter identifier |
| `evidence` | Optional image reference and review state |

The current image observer provides a bounding box and class, but it does not infer latitude, longitude, heading, distance, severity, or motion. Those signals must come from a synchronized device or another validated source.

### Edge-cost model and graph search

For each directed edge, the system should estimate travel time for the requested departure context. Fresh, map-matched and sufficiently corroborated observations can contribute a separate road-risk or delay adjustment. The route solver then searches over the resulting edge costs and returns several distinct candidates when available.

The cost model must not treat every pothole box as a closure. It should apply confidence and freshness thresholds, combine repeated reports, expire old events, and preserve a safe fallback path when observation quality is weak. Route explanations should identify which inputs affected the ranking.

## Current repository mapping

| Target component | Existing code or asset | Current gap |
| --- | --- | --- |
| Graph search | `src/pulsegraph/routing/dynamic_astar.py` | Route costs and return values need a versioned public contract |
| Graph data | `data/interim/abidjan_strongly_connected.graphml` | This is a static snapshot; downstream users need a graph adapter contract |
| Image detector | `src/pulsegraph/vision/road_observer.py` and HF weights | Single custom pothole class plus generic COCO objects; no built-in camera geolocation |
| Observation matching | `PulseRoadObserver.match_observation_to_edge(...)` | Accepts supplied coordinates; not fused with the route planner's live edge costs |
| Traffic model | `src/pulsegraph/models/stgcn.py` and `models/pulse_stgcn.pt` | Trained using METR-LA; its broad speed multiplier is not an Abidjan edge-level ETA model |
| Python/API integration | Routing modules and `app/api/main.py` | No single `PulseGraphRouter.plan_route(...)` façade or stable integration package yet |
| User demo | `app.py` | Demonstrates graph routing, but does not load YOLO or use image detections in route costs |

The public Hugging Face repository currently hosts only the two vision checkpoints used by `PulseRoadObserver`. It is a vision component release, not the final reusable graph-and-vision route model.

## Model and data requirements

The existing vision training split has 200 training and 100 validation images from an external pothole dataset. It can evaluate the detector on that split, but it cannot train or validate Abidjan-specific edge delays.

To train and verify the route-intelligence model, collect or obtain aligned records containing:

1. Road-segment identity and direction from the graph.
2. Timestamped GPS/speed probes or completed trip times per segment.
3. Camera frames synchronized to those probes, with capture location and heading.
4. Confirmed hazard labels, event start/end times, and review provenance.
5. Relevant context such as departure time, rain, and vehicle category.

Split evaluation by time and corridor to reduce leakage between nearby observations. Keep a simple graph-routing baseline and a no-vision model for comparisons.

## Evaluation criteria

Evaluate each layer independently and then end to end:

- **Vision:** precision, recall, mAP, and false alarms on representative local footage.
- **Travel time:** MAE/RMSE and high-percentile ETA error on held-out trips and corridors.
- **Routing:** ETA error, delay relative to the best observed route, route stability, and detour cost.
- **Observation fusion:** stale-event rejection, correct directed-edge matching, and benefit over the no-vision baseline.
- **Integration:** a clean installation in another small application using documented inputs and outputs.

Do not claim that the system avoids more delays than another navigation service until there is a defined, repeatable comparison on representative data.

## Implementation milestones

1. Define shared dataclasses or schemas for `TripRequest`, `RoadObservation`, `EdgeCost`, and `RouteOption`.
2. Add a `PulseGraphRouter` façade that accepts a graph and observations, calls map matching, and passes validated edge costs to the graph solver.
3. Make observation confidence, freshness, corroboration, and expiry explicit configuration. Add tests that confirm a weak or stale detection cannot create a closure or trigger a large detour.
4. Collect synchronized Abidjan traffic and vision data; train and compare edge-delay models against graph-only and historical baselines.
5. Package the stable engine and publish its API, examples, model assets, and evaluation card. Keep Streamlit as one example client.

## Safety boundary

PulseGraph is decision support for route planning. It must not command steering or braking. Computer-vision outputs should be presented as evidence, and uncertain or stale observations should remain reviewable instead of silently changing the graph.
