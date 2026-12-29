"""Fine-tune PulseGraph road vision and promote only a held-out improvement."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_YAML = ROOT / "data/vision/road_damage_v3_quick/data.yaml"
INITIAL_WEIGHTS = ROOT / "models/vision/road_surface_v2.pt"
RUN_DIR = ROOT / "runs/vision"
RUN_NAME = "pulsegraph_road_v3_quick_hard_negatives"
RUN_ROOT = RUN_DIR / RUN_NAME
BEST_SRC = RUN_ROOT / "weights/best.pt"
CANDIDATE_DST = ROOT / "models/vision/road_surface_v3.pt"
SUMMARY_PATH = RUN_ROOT / "evaluation_summary.json"


def class_metrics(result, class_index: int = 0) -> dict[str, float]:
    """Read the pothole class metrics even though the candidate has two classes."""
    box = result.box
    ap50 = getattr(box, "ap50", [])
    precision = getattr(box, "p", [])
    recall = getattr(box, "r", [])
    if len(ap50) <= class_index:
        raise RuntimeError("Aucune métrique de nid-de-poule n’a été calculée.")
    return {
        "precision": float(precision[class_index]),
        "recall": float(recall[class_index]),
        "map50": float(ap50[class_index]),
        "map50_95": float(box.maps[class_index]),
    }


def evaluate(weights: Path, split: str, YOLO, device: str) -> dict[str, float]:
    model = YOLO(str(weights))
    result = model.val(
        data=str(DATA_YAML),
        split=split,
        imgsz=512,
        batch=8,
        device=device,
        workers=2,
        plots=False,
        verbose=False,
        project=str(RUN_ROOT / "evaluation"),
        name=f"{weights.stem}_{split}",
        exist_ok=True,
    )
    return class_metrics(result)


def main() -> None:
    if not DATA_YAML.is_file() or not INITIAL_WEIGHTS.is_file():
        raise SystemExit("Le dataset v3 et models/vision/road_surface_v2.pt doivent exister.")

    try:
        import torch
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Installe PyTorch et ultralytics dans l’environnement du projet.") from exc

    device = 0 if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if device == 0 else "CPU"
    print(f"Fine-tuning YOLO11s sur {device_name}; les poids actifs ne seront pas modifiés pendant l’expérience.")

    baseline_val = evaluate(INITIAL_WEIGHTS, "val", YOLO, device)
    baseline_test = evaluate(INITIAL_WEIGHTS, "test", YOLO, device)
    print(f"Baseline nid-de-poule · val={baseline_val} · test={baseline_test}")

    model = YOLO(str(INITIAL_WEIGHTS))
    model.train(
        data=str(DATA_YAML),
        epochs=8,
        imgsz=512,
        batch=8,
        device=device,
        workers=2,
        patience=3,
        project=str(RUN_DIR),
        name=RUN_NAME,
        exist_ok=True,
        amp=device != "cpu",
        optimizer="AdamW",
        lr0=0.0005,
        lrf=0.03,
        cos_lr=True,
        weight_decay=0.001,
        mosaic=0.4,
        close_mosaic=2,
        mixup=0.0,
        hsv_s=0.25,
        hsv_v=0.25,
        degrees=2.0,
        translate=0.05,
        scale=0.30,
        seed=42,
        deterministic=True,
        plots=False,
    )
    if not BEST_SRC.is_file():
        raise FileNotFoundError(f"Checkpoint candidat absent : {BEST_SRC}")

    candidate_val = evaluate(BEST_SRC, "val", YOLO, device)
    candidate_test = evaluate(BEST_SRC, "test", YOLO, device)
    summary = {
        "dataset": str(DATA_YAML.relative_to(ROOT)),
        "checkpoint_start": str(INITIAL_WEIGHTS.relative_to(ROOT)),
        "checkpoint_candidate": str(BEST_SRC.relative_to(ROOT)),
        "baseline_val_pothole": baseline_val,
        "baseline_test_pothole": baseline_test,
        "candidate_val_pothole": candidate_val,
        "candidate_test_pothole": candidate_test,
    }
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Candidat · val={candidate_val} · test={candidate_test}")
    print(f"Mesures enregistrées : {SUMMARY_PATH}")

    # Require a meaningful improvement on the untouched capture-group test set,
    # with no material loss in recall or precision for the GPS-relevant class.
    accepted = (
        candidate_test["map50"] >= baseline_test["map50"] + 0.01
        and candidate_test["recall"] >= baseline_test["recall"] - 0.02
        and candidate_test["precision"] >= baseline_test["precision"] - 0.05
    )
    if accepted:
        CANDIDATE_DST.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(BEST_SRC, CANDIDATE_DST)
        print(f"Candidat accepté : {CANDIDATE_DST}")
    else:
        print("Le candidat n’a pas dépassé le seuil de promotion; le checkpoint actif est conservé.")


if __name__ == "__main__":
    main()
