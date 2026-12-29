# Abidjan public transport source data

`abidjan_gtfs_2021.zip` and the two CSV files in this directory were downloaded
from the DigitalTransport4Africa / Jungle Bus Abidjan 2021 project:

- Project: <https://gitlab.com/digitaltransport/data/africa/abidjan_2>
- Source folder: `Abidjan_2021/Données`
- GTFS feed version: `202112291340`; service dates: 2021-09-01 through 2022-06-01
- Data scope: mapped formal SOTRA services and informal transport (gbaka and
  woro-woro), routes, stop locations, route shapes, and scheduled headways.
- License: OpenStreetMap-derived data, ODbL 1.0. Attribute © OpenStreetMap
  contributors, Jungle Bus / DigitalTransport4Africa, and OSM-CI. Any derived
  database that uses these records must follow ODbL share-alike requirements.

The route and stop geometry can add Abidjan-specific spatial context. The feed
is several years old and scheduled service is not a measured vehicle count or
road-speed observation. `abidjantransport_traces.csv` is a public catalogue of
trace IDs and dates, not the GPX measurements themselves; the OSM GPX download
endpoint returned HTTP 401 during this work, so those traces were not treated as
accessible training data.

The extracted `gtfs_2021/` folder is reproducible from the ZIP and is ignored by
Git. Build edge context with:

```bash
python scripts/build_abidjan_transit_features.py
```

This produces `data/processed/abidjan_transit_edge_features.json`. It is a
bounded route-exposure prior, not a learned traffic prediction.
