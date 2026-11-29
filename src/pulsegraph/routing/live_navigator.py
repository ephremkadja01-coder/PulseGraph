import time
import networkx as nx
import osmnx as ox
from pulsegraph.routing.dynamic_astar import time_dependent_astar
from pulsegraph.routing.vrp_optimizer import optimize_multi_drop_delivery


class LiveNavigationEngine:
    """
    Moteur de navigation embarquee temps reel (architecture inspiree d'Uber Traffic Graph & Tesla Online Routing) :
    1. Map-Matching continu des pings GPS du conducteur.
    2. Assimilation de la vitesse reelle observee dans les poids du graphe (crowdsourcing passif).
    3. Re-optimisation dynamique et declenchement de reroutage uniquement si le gain depasse un seuil.
    """

    def __init__(self, G: nx.MultiDiGraph):
        self.G = G
        # Cache des vitesses observees en direct par les conducteurs : {(u, v): (speed_kmh, timestamp)}
        self.live_observed_speeds: dict[tuple[int, int], tuple[float, float]] = {}

    def ingest_gps_ping(
        self,
        lat: float,
        lon: float,
        observed_speed_kmh: float | None = None,
    ) -> dict:
        """
        Recale la position GPS sur l'arete dirigee la plus proche et met a jour
        la vitesse reelle du troncon si le vehicule est en mouvement.
        """
        u, v, key = ox.distance.nearest_edges(self.G, lon, lat)
        u, v = int(u), int(v)
        edge_data = self.G[u][v][key]
        road_name = edge_data.get("name", "Voie locale")
        if isinstance(road_name, list):
            road_name = " / ".join(road_name)

        if observed_speed_kmh is not None and observed_speed_kmh >= 0.0:
            self.live_observed_speeds[(u, v)] = (float(observed_speed_kmh), time.time())
            # Mise a jour dynamique du travel_time sur le graphe en memoire (lissage exponentiel)
            length_m = float(edge_data.get("length", 50.0))
            eff_speed_ms = max(observed_speed_kmh, 3.0) / 3.6
            observed_tt = length_m / eff_speed_ms
            old_tt = float(edge_data.get("travel_time", observed_tt))
            edge_data["travel_time"] = round(0.35 * old_tt + 0.65 * observed_tt, 2)

        return {
            "matched_edge": (u, v),
            "current_node": v,
            "road_name": str(road_name),
            "live_segments_tracked": len(self.live_observed_speeds),
        }

    def step_navigation(
        self,
        current_lat: float,
        current_lon: float,
        remaining_destinations: list[tuple[float, float]],
        current_route_nodes: list[int] | None = None,
        observed_speed_kmh: float | None = None,
        departure_hour: int = 17,
        weather: str = "clear",
        vehicle_type: str = "car",
        avoid_tolls: bool = False,
        avoid_bad_roads: bool = False,
        reroute_threshold_min: float = 2.5,
    ) -> dict:
        """
        Execute un cycle complet de navigation temps reel pendant la conduite.
        """
        match_info = self.ingest_gps_ping(current_lat, current_lon, observed_speed_kmh)
        curr_node = match_info["current_node"]

        dest_nodes = [
            int(ox.distance.nearest_nodes(self.G, d_lon, d_lat))
            for d_lat, d_lon in remaining_destinations
        ]

        # Calcul du meilleur itineraire depuis la position actuelle avec le graphe mis a jour
        fresh_plan = optimize_multi_drop_delivery(
            G=self.G,
            depot_node=curr_node,
            dropoff_nodes=dest_nodes,
            departure_hour=departure_hour,
            weather=weather,
            vehicle_type=vehicle_type,
            avoid_tolls=avoid_tolls,
            avoid_bad_roads=avoid_bad_roads,
        )

        reroute_triggered = False
        gain_vs_active_min = 0.0
        alert_message = f"Sur {match_info['road_name']} — Itinéraire optimal maintenu."

        # Evaluation de l'itineraire precedemment suivi par le conducteur (comme Tesla Online Routing)
        if current_route_nodes and len(current_route_nodes) >= 2 and curr_node in current_route_nodes:
            idx = current_route_nodes.index(curr_node)
            rem_path = current_route_nodes[idx:]
            if len(rem_path) >= 2:
                rem_sec = 0.0
                for a, b in zip(rem_path[:-1], rem_path[1:]):
                    if self.G.has_edge(a, b):
                        ed = min(self.G[a][b].values(), key=lambda d: float(d.get("travel_time", 10.0)))
                        rem_sec += float(ed.get("travel_time", 10.0))
                active_rem_min = round(rem_sec / 60.0, 1)
                gain_vs_active_min = round(active_rem_min - fresh_plan["total_duration_min"], 1)

                if gain_vs_active_min >= reroute_threshold_min:
                    reroute_triggered = True
                    alert_message = (
                        f"Reroutage IA déclenché sur {match_info['road_name']} : "
                        f"nouveau chemin trouvé (-{gain_vs_active_min} min gagnées) !"
                    )

        return {
            "telemetry": match_info,
            "reroute_triggered": reroute_triggered,
            "gain_vs_active_min": gain_vs_active_min,
            "alert_message": alert_message,
            "updated_plan": fresh_plan,
        }
