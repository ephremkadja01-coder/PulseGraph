# Données trafic Abidjan

## Données réellement disponibles

| Source | Ce qu’elle apporte | Usage PulseGraph | Limite |
| --- | --- | --- | --- |
| OSM / graphe routier local | Géométrie, sens, classes de voies, carrefours et attributs OSM | Graphe de routage et contexte de voie | Ne mesure pas le trafic actuel |
| DigitalTransport4Africa / Jungle Bus GTFS Abidjan 2021 | 109 lignes gbaka et 170 lignes woro-woro reconnues dans le feed, tracés, arrêts et fréquences | Compter les itinéraires informels qui partagent chaque arête routière | Feed daté de 2021, horaires planifiés, pas de vitesse ni de volume observé |
| Open-Meteo | Pluie et météo courantes à Abidjan | Variable météo attachée aux mesures TomTom | Une météo seule ne fournit aucune étiquette de congestion |
| TomTom Flow Segment Data | Vitesse actuelle et vitesse libre au point de mesure | Sondes sur 10 corridors; append CSV horodaté pour former des séquences locales | `TOMTOM_API_KEY` requis; aucune clé configurée dans cet environnement |
| Traces GPS OSM référencées dans le catalogue du projet | Identifiants et dates de traces gbaka/woro-woro | Aucun usage d’apprentissage | Les fichiers GPX ont répondu HTTP 401 pendant la vérification; les métadonnées CSV ne sont pas des trajectoires |
| Traaf Open Data | Catalogue de réseau et flux de mobilité | Source à réévaluer lorsqu’un flux public sera alimenté | Le portail consulté indique que les flux temps réel sont vides |

Les données GTFS sont attribuées dans `data/raw/abidjan_transport/README.md`. Les couches dérivées suivent ODbL 1.0. Le feature JSON encode le nombre de tracés et d’arrêts informels approchés sur les arêtes routières.

## Collecter des vitesses locales

Le serveur FastAPI utilise `TOMTOM_API_KEY` pour `POST /api/telemetry/sync-external`. Chaque synchronisation interroge les 10 points définis dans `ABIDJAN_VITAL_CORRIDORS`, injecte les vitesses reçues dans les pénalités GPS en mémoire et les ajoute à `data/raw/abidjan_traffic_probes.csv`, avec pluie et température Open-Meteo si elles sont disponibles.

```bash
TOMTOM_API_KEY="$TOMTOM_API_KEY" .venv/bin/python -m uvicorn app.api.main:app --host 127.0.0.1 --port 8000
.venv/bin/python scripts/collect_abidjan_traffic.py --interval-minutes 15
```

La valeur de la clé doit être fournie dans l’environnement du shell et ne doit pas être écrite dans Git. Il faut une collecte continue pendant au moins 14 jours. L’entraînement exige au moins 1 000 créneaux de 15 minutes complets, sans trou temporel, pour les 10 corridors.

## Entraîner sur la Quadro T500

```bash
.venv/bin/python scripts/train_abidjan_traffic.py --epochs 50 --batch-size 8 --max-temp-c 78
```

Le script utilise seulement le CSV des sondes Abidjan, pas `metr_la.npz` et pas le générateur synthétique. Il vérifie le secteur, le nom du GPU, CUDA et la température au départ de chaque époque; il s’arrête si un contrôle échoue. Le modèle est séparé du checkpoint METR-LA, et son MAE de test est comparé à une référence de persistance. Il ne devient disponible à l’inférence que si des sondes récentes existent et si le départ concerne l’heure courante; sinon le système conserve son prior d’heure/météo.

## Ce qui manque pour une vraie ETA par rue

Les 10 sondes donnent une couverture de corridors, pas un capteur sur chacune des 56 341 intersections. Les GPS de PulseGraph, une flotte partenaire ou d’autres flux autorisés doivent apporter plus de vitesses anonymisées et réparties dans les communes. Sans ces données, un ETA précis de rue ou un effet quantifié de la pluie, des gbakas, des travaux et des jours d’école ne peut pas être appris honnêtement. Ces facteurs restent des features ou des priors dont l’influence doit être validée sur des observations réelles.
