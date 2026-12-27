# Entraînement du détecteur de dommages routiers

Le checkpoint `models/vision/road_surface_v2.pt` est un YOLO11s fine-tuné pour une seule classe : `pothole_damage`. Il ne détecte pas directement les inondations. L'interface signale séparément des zones de couleur compatibles avec de l'eau au moyen d'une heuristique OpenCV, qui n'est pas une confirmation de crue.

## Données et entraînement

Le script `scripts/train_vision_v2.py` a importé le dataset Hugging Face `Ryukijano/Pothole-detection-Yolov8`, puis entraîné 40 époques sur 200 images train et 100 images validation. Le meilleur checkpoint a été obtenu à l'époque 35. L'AMP est désactivé pour éviter les pertes NaN constatées sur la NVIDIA T500; le batch a été ramené de 8 à 4 pour tenir dans sa mémoire.

```bash
python scripts/train_vision_v2.py
```

Le script copie le meilleur checkpoint dans `models/vision/road_surface_v2.pt`. Le dossier de données local et les journaux `runs/` sont ignorés par Git.

## Mesures sur la validation

| Mesure au meilleur checkpoint | Résultat |
| --- | ---: |
| Précision | 0,512 |
| Rappel | 0,465 |
| mAP50 | 0,453 |
| mAP50–95 | 0,213 |

Ce jeu est petit et provient d'un dataset externe. Ces résultats ne démontrent pas une performance fiable sur les routes d'Abidjan et ne justifient pas une décision de conduite automatique. L'interface présente les sorties comme des candidats à vérifier; aucun candidat isolé ne change le trajet.

## Inférence

`PulseRoadObserver` utilise le CPU par défaut. Le GPU peut être activé explicitement avec `PULSEGRAPH_VISION_DEVICE=0`. Une image fixe ne donne pas, à elle seule, la distance physique du trou, le GPS fiable de la prise de vue ou l'état réel de la voie; ces informations doivent venir d'un dispositif caméra/GPS synchronisé et de validations terrain.
