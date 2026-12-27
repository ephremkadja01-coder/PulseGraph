# Préparer le déploiement PulseGraph

## Application de navigation sur Streamlit Community Cloud

L'entrée de l'application est `app.py`. Le fichier `requirements.txt` contient les dépendances nécessaires à cette application. Les dépendances FastAPI, vision et entraînement sont dans `requirements-full.txt` pour les environnements de développement complets.

L'application lit le graphe local `data/interim/abidjan_strongly_connected.graphml` et les données STGCN dans `data/raw/` et `data/processed/`. Ces fichiers doivent être présents dans le dépôt déployé. Le graphe pèse environ 76 Mo; un démarrage à froid doit le charger en mémoire. La carte utilise des tuiles externes dans le navigateur.

1. Pousser la branche `main` sur GitHub.
2. Dans Streamlit Community Cloud, créer une application à partir du dépôt, branche `main`, entrée `app.py`.
3. Choisir Python 3.12 pour correspondre à la version par défaut annoncée par Community Cloud au moment de la rédaction.
4. Ne pas ajouter de secret pour le parcours actuel : la navigation ne demande pas de clé API.
5. Vérifier le démarrage à froid, les recherches, le calcul d'itinéraires et la géolocalisation dans un navigateur servi en HTTPS.

## Modèle de détection sur Hugging Face Hub

Le checkpoint utilisé par l'observateur vision est `models/vision/road_surface_v2.pt` (YOLO11s, classe `pothole_damage`). L'app Streamlit de navigation ne le charge pas. Le modèle de trafic utilisé par le calcul d'itinéraire est le STGCN distinct `models/pulse_stgcn.pt`.

Avant de créer un dépôt public de modèle, confirmer les droits de redistribution du dataset source et les conditions applicables aux poids YOLO11s. La fiche du dataset source déclare `openrail`, mais sa README est vide; ce dépôt ne contient donc pas assez d'information pour attribuer une licence de redistribution. Garder le dépôt privé jusqu'à ce que ces droits soient établis.

Après validation des droits, créer un dépôt Hugging Face de type `model`, y ajouter le checkpoint et une fiche de modèle qui précise la provenance des données, les métriques de `docs/vision_training.md`, les limites, la licence confirmée et les instructions d'inférence. Ne pas présenter les scores actuels comme une validation terrain à Abidjan.

## Hugging Face Spaces

Pour héberger l'application entière dans un Space Hugging Face, utiliser le SDK Docker avec une image Streamlit. Le SDK Streamlit dédié de Spaces est déprécié. Le déploiement Community Cloud décrit plus haut reste la voie directe pour une application Streamlit reliée à GitHub.

## Lancement local à faible consommation

```bash
PULSEGRAPH_VISION_DEVICE=cpu OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  nice -n 10 python -m streamlit run app.py --server.address 127.0.0.1
```

L'application de navigation ne lance pas YOLO. Garder les calculs de vision et l'entraînement séparés de l'instance Streamlit de production.
