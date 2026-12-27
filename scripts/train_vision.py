"""Fine-tune YOLO11n on the annotated PulseGraph road dataset."""

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

from pulsegraph.config import PROJECT_ROOT


def train_vision(
    data_yaml: Path,
    epochs: int = 50,
    image_size: int = 640,
    batch_size: int = 8,
    workers: int = 4,
    device: str | None = None,
) -> Path:
    data_yaml = data_yaml.resolve()
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Fichier dataset YOLO introuvable : {data_yaml}")

    dataset_root = data_yaml.parent
    required_dirs = (
        dataset_root / "images" / "train",
        dataset_root / "images" / "val",
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "val",
    )
    missing = [str(path) for path in required_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Dataset annoté incomplet. Créez les dossiers YOLO train/val : " + ", ".join(missing)
        )
    if not any((dataset_root / "images" / "train").iterdir()):
        raise ValueError("Aucune image d'entraînement dans data/vision/images/train.")
    if not any((dataset_root / "images" / "val").iterdir()):
        raise ValueError("Aucune image de validation dans data/vision/images/val.")

    chosen_device = device or ("0" if torch.cuda.is_available() else "cpu")
    use_amp = chosen_device != "cpu" and torch.cuda.is_available()
    if chosen_device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError(
            f"GPU demandé ({chosen_device}) mais CUDA n'est pas disponible. "
            "Utilisez --device cpu pour un essai lent, ou lancez l'entraînement sur la Quadro T500."
        )

    model = YOLO("yolo11n.pt")
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=image_size,
        batch=batch_size,
        device=chosen_device,
        workers=workers,
        amp=use_amp,
        project=str(PROJECT_ROOT / "models" / "vision" / "runs"),
        name="pulsegraph_yolo11n",
        exist_ok=True,
    )

    best_run_weight = (
        PROJECT_ROOT / "models" / "vision" / "runs" / "pulsegraph_yolo11n" / "weights" / "best.pt"
    )
    if not best_run_weight.is_file():
        raise FileNotFoundError(f"Ultralytics n'a pas produit le checkpoint attendu : {best_run_weight}")

    target = PROJECT_ROOT / "models" / "vision" / "best.pt"
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_run_weight, target)
    print(f"Checkpoint PulseGraph sauvegardé : {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Entraîne PulseGraph YOLO11n pour l'observation routière.")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "vision" / "data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default=None, help="0 pour GPU CUDA, cpu pour processeur")
    args = parser.parse_args()
    train_vision(args.data, args.epochs, args.imgsz, args.batch, args.workers, args.device)


if __name__ == "__main__":
    main()
