"""Audit YOLO detection data before starting a road-vision training run."""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "vision" / "road_damage_v2"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def source_group(image_path: Path) -> str:
    """Collapse Roboflow augmentation suffixes to their source image name."""
    stem = re.sub(r"\.rf\..+$", "", image_path.stem)
    return re.sub(r"^(tr|ts|va)_", "", stem)


def audit_split(split: str) -> dict:
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split
    images = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    classes: Counter[str] = Counter()
    groups: Counter[str] = Counter()
    hashes: dict[str, str] = {}
    errors: list[str] = []
    empty_labels = 0
    box_count = 0

    for image in images:
        groups[source_group(image)] += 1
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in hashes:
            errors.append(f"images dupliquées: {hashes[digest]} et {image.name}")
        hashes[digest] = image.name

        label = label_dir / f"{image.stem}.txt"
        if not label.is_file():
            errors.append(f"annotation manquante: {label.relative_to(ROOT)}")
            continue
        lines = [line.split() for line in label.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            empty_labels += 1
        for line_number, values in enumerate(lines, start=1):
            if len(values) != 5:
                errors.append(f"annotation invalide: {label.name}:{line_number} (5 champs attendus)")
                continue
            try:
                class_id = values[0]
                x, y, width, height = map(float, values[1:])
            except ValueError:
                errors.append(f"annotation invalide: {label.name}:{line_number} (valeur non numérique)")
                continue
            if min(x, y, width, height) < 0 or max(x, y, width, height) > 1 or width == 0 or height == 0:
                errors.append(f"annotation hors limites: {label.name}:{line_number}")
                continue
            classes[class_id] += 1
            box_count += 1

    return {
        "images": len(images),
        "boxes": box_count,
        "classes": dict(classes),
        "empty_labels": empty_labels,
        "source_groups": len(groups),
        "repeated_source_groups": sum(count > 1 for count in groups.values()),
        "hashes": set(hashes),
        "groups": set(groups),
        "errors": errors,
    }


def main() -> None:
    summaries = {split: audit_split(split) for split in ("train", "val")}
    for split, result in summaries.items():
        print(
            f"{split}: {result['images']} images, {result['boxes']} boîtes, "
            f"classes={result['classes']}, labels vides={result['empty_labels']}, "
            f"sources répétées={result['repeated_source_groups']}"
        )
        for error in result["errors"]:
            print(f"  ERREUR: {error}")
        if result["images"] and result["empty_labels"] == 0:
            print(f"  AVERTISSEMENT: {split} ne contient aucune image négative (route sans danger annoté).")
        if len(result["classes"]) < 2:
            print(f"  AVERTISSEMENT: {split} ne couvre qu'une seule classe de détection.")

    overlap = summaries["train"]["hashes"] & summaries["val"]["hashes"]
    group_overlap = summaries["train"]["groups"] & summaries["val"]["groups"]
    print(f"Doublons exacts entre train et val: {len(overlap)}")
    print(f"Sources partagées entre train et val: {len(group_overlap)}")
    if not summaries["train"]["images"] or not summaries["val"]["images"]:
        raise SystemExit("Audit bloqué: les deux splits doivent contenir des images.")
    if any(summary["errors"] for summary in summaries.values()):
        raise SystemExit("Audit bloqué: corrige les annotations et doublons signalés.")
    if overlap or group_overlap:
        raise SystemExit("Audit bloqué: fuite de données entre train et val.")
    print("Audit structurel réussi. Vérifie aussi que la validation représente les routes réelles.")


if __name__ == "__main__":
    main()
