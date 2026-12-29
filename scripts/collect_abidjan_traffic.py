"""Poll the local API so TomTom corridor probes accumulate for Abidjan training."""

import argparse
import json
import time
from datetime import datetime, timezone
from urllib.error import URLError
from urllib.request import Request, urlopen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/telemetry/sync-external")
    parser.add_argument("--interval-minutes", type=int, default=15)
    args = parser.parse_args()
    if args.interval_minutes < 5:
        parser.error("interval-minutes doit être au moins 5 pour ménager le quota du fournisseur.")

    interval = args.interval_minutes * 60
    print(f"Collecte TomTom Abidjan toutes les {args.interval_minutes} min; Ctrl+C pour arrêter.", flush=True)
    while True:
        started = time.monotonic()
        request = Request(args.api, data=b"", method="POST")
        try:
            with urlopen(request, timeout=120) as response:
                payload = json.loads(response.read().decode("utf-8"))
            count = int(payload.get("probes_injected", 0))
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            print(f"{stamp} · {count} corridors observés", flush=True)
            if count == 0:
                print("Aucune sonde : vérifie TOMTOM_API_KEY côté serveur et la couverture TomTom.", flush=True)
        except (OSError, URLError, ValueError) as exc:
            print(f"Collecte échouée : {exc}", flush=True)
        time.sleep(max(1.0, interval - (time.monotonic() - started)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Collecte interrompue.")
