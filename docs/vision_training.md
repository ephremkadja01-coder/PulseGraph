# Entraînement du modèle de vision PulseGraph

Le modèle cible est YOLO11n, affiné sur six classes : `pothole`, `flooded_road`,
`car`, `bus_gbaka`, `motorcycle` et `obstacle`. Le fichier de classes et les
chemins d'images sont définis dans `data/vision/data.yaml`.

## Préparer les annotations

Placer les images et leurs annotations YOLO dans les dossiers suivants :

```text
data/vision/
├── images/{train,val}/
└── labels/{train,val}/
```

Chaque image doit avoir un fichier texte de même nom dans le dossier `labels`
correspondant. Une ligne d'annotation suit le format YOLO :
`class_id x_center y_center width height`, avec les coordonnées normalisées
entre 0 et 1. Les identifiants de classe sont listés dans `data.yaml`.

## Entraîner

Après installation des dépendances Python du projet :

```bash
python scripts/train_vision.py --epochs 50 --imgsz 640 --batch 8 --workers 4
```

Le script utilise automatiquement CUDA si disponible, sinon le CPU. Pour forcer
la Quadro T500, ajouter `--device 0`. Les poids entraînés sont copiés vers
`models/vision/best.pt`; les sorties détaillées restent sous
`models/vision/runs/pulsegraph_yolo11n/`.

Un checkpoint PulseGraph utilisable n'est pas fourni avant l'entraînement sur
des images annotées d'Abidjan. Le modèle COCO `yolo11n.pt` est seulement le point
de départ du fine-tuning.
