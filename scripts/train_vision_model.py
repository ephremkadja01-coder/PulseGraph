import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data" / "vision" / "road_damage" / "data.yaml"
INITIAL_WEIGHTS = ROOT / "yolo11n.pt"
RUN_DIR = ROOT / "runs" / "vision"
BEST_SRC = RUN_DIR / "pulsegraph_road_v1" / "weights" / "best.pt"
BEST_DST = ROOT / "models" / "vision" / "best.pt"


def main() -> None:
    if not DATA_YAML.is_file():
        raise SystemExit(f"Dataset YAML introuvable : {DATA_YAML}")
    if not INITIAL_WEIGHTS.is_file():
        raise SystemExit(f"Poids YOLO11n introuvables : {INITIAL_WEIGHTS}")

    for split in ("train", "val"):
        image_dir = DATA_YAML.parent / "images" / split
        label_dir = DATA_YAML.parent / "labels" / split
        if not image_dir.is_dir() or not any(image_dir.iterdir()):
            raise SystemExit(f"Images {split} absentes ou vides : {image_dir}")
        if not label_dir.is_dir() or not any(label_dir.glob("*.txt")):
            raise SystemExit(f"Annotations {split} absentes ou vides : {label_dir}")

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Dépendance manquante (torch ou ultralytics). Active l'environnement du projet, "
            "puis installe PyTorch et ultralytics avant de lancer l'entraînement."
        ) from exc

    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"
    print(f"Entrainement YOLO11n sur : {device_name}")
    if device == "cpu":
        print("CUDA indisponible : l'entraînement CPU peut être nettement plus lent.")

    model = YOLO(str(INITIAL_WEIGHTS))
    model.train(
        data=str(DATA_YAML),
        epochs=25,
        imgsz=640,
        batch=8,
        device=device,
        workers=2,
        patience=8,
        project=str(RUN_DIR),
        name="pulsegraph_road_v1",
        exist_ok=True,
        amp=device != "cpu",
    )

    if not BEST_SRC.is_file():
        raise FileNotFoundError(f"Entraînement terminé sans checkpoint best.pt : {BEST_SRC}")

    BEST_DST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(BEST_SRC, BEST_DST)
    print(f"Modèle sauvegardé avec succès : {BEST_DST}")


if __name__ == "__main__":
    main()
