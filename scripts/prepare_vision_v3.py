"""Build a group-separated two-class YOLO dataset from the curated sources."""

from __future__ import annotations

import re
import hashlib
import shutil
from collections import Counter
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/vision/external/road_damage_zenodo_18528034/data"
EXISTING = ROOT / "data/vision/road_damage_v2"
TARGET = ROOT / "data/vision/road_damage_v3"
VALIDATION_GROUPS = {"drive_2025-02-26_20"}
TEST_GROUPS = {"legacy"}


def capture_group(stem: str) -> str:
    match = re.match(r"vlcsnap[-_](\d{4}-\d\d-\d\d)-?(\d\d)h", stem)
    if match:
        return f"drive_{match.group(1)}_{match.group(2)}"
    if stem.startswith("vlcsnap-"):
        return "legacy"
    match = re.match(r"(\d{8})_", stem)
    if match:
        return f"phone_{match.group(1)}"
    return f"single_{stem}"


def copy_image_and_labels(image: Path, label_lines: list[str], split: str, prefix: str) -> int:
    target_name = f"{prefix}_{image.stem}"
    target_image = TARGET / "images" / split / f"{target_name}{image.suffix.lower()}"
    target_label = TARGET / "labels" / split / f"{target_name}.txt"
    target_image.parent.mkdir(parents=True, exist_ok=True)
    target_label.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(image, target_image)
    target_label.write_text("\n".join(label_lines) + ("\n" if label_lines else ""), encoding="utf-8")
    return len(label_lines)


def main() -> None:
    if not SOURCE.is_dir():
        raise SystemExit(f"Source Zenodo extraite introuvable : {SOURCE}")
    source_images = sorted((SOURCE / "images").glob("*.jpg"))
    if not source_images:
        raise SystemExit("Aucune image Zenodo trouvée.")

    marker = TARGET / "ATTRIBUTION.md"
    if TARGET.exists() and not marker.is_file():
        raise SystemExit(f"Refus de réécrire un dossier sans marqueur de génération : {TARGET}")
    if TARGET.exists():
        for generated_root in (TARGET / "images", TARGET / "labels"):
            if generated_root.exists():
                for generated_file in generated_root.rglob("*"):
                    if generated_file.is_file():
                        generated_file.unlink()
        for generated_file in (TARGET / "data.yaml", marker):
            generated_file.unlink(missing_ok=True)

    counts = {split: Counter() for split in ("train", "val", "test")}
    seen_hashes = {split: set() for split in ("train", "val", "test")}
    boxes = {split: Counter() for split in ("train", "val", "test")}
    for image in source_images:
        group = capture_group(image.stem)
        split = "val" if group in VALIDATION_GROUPS else "test" if group in TEST_GROUPS else "train"
        label_path = SOURCE / "labels-YOLO" / f"{image.stem}.txt"
        if not label_path.is_file():
            raise SystemExit(f"Annotation manquante : {label_path}")
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in seen_hashes[split]:
            print(f"Doublon exact ignoré dans {split}: {image.name}")
            continue
        potholes: list[str] = []
        manholes: list[str] = []
        for line_number, raw_line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
            values = raw_line.split()
            if not values:
                continue
            if len(values) != 5:
                raise SystemExit(f"Format YOLO incorrect : {label_path}:{line_number}")
            if values[0] == "0":
                potholes.append("0 " + " ".join(values[1:]))
            elif values[0] == "2":
                manholes.append("1 " + " ".join(values[1:]))
            elif values[0] != "1":
                raise SystemExit(f"Classe non prévue {values[0]} dans {label_path}")
        label_lines = potholes + manholes
        copy_image_and_labels(image, label_lines, split, "zenodo")
        seen_hashes[split].add(digest)
        counts[split]["images"] += 1
        counts[split]["potholes"] += len(potholes)
        counts[split]["manholes"] += len(manholes)
        counts[split]["negative_for_selected_classes"] += int(not label_lines)

    # Keep the original PulseGraph pothole examples in train only; its validation
    # split was already used to select the existing checkpoint.
    old_images = sorted((EXISTING / "images" / "train").glob("*.jpg"))
    for image in old_images:
        digest = hashlib.sha256(image.read_bytes()).hexdigest()
        if digest in seen_hashes["train"]:
            print(f"Doublon exact PulseGraph ignoré: {image.name}")
            continue
        label_path = EXISTING / "labels" / "train" / f"{image.stem}.txt"
        label_lines = []
        for raw_line in label_path.read_text(encoding="utf-8").splitlines():
            values = raw_line.split()
            if len(values) == 5:
                label_lines.append("0 " + " ".join(values[1:]))
        boxes["train"]["existing_potholes"] += copy_image_and_labels(image, label_lines, "train", "pulsegraph")
        seen_hashes["train"].add(digest)
        counts["train"]["existing_images"] += 1

    yaml_path = TARGET / "data.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(TARGET.resolve()),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "pothole_damage", 1: "manhole"},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (TARGET / "ATTRIBUTION.md").write_text(
        "# Données de vision PulseGraph v3\n\n"
        "Les images `zenodo_*` viennent de *Road Damage Dataset: Potholes, Cracks and Manholes*, "
        "Enrico Giordani, Lorenzo Arcioni, Manuel Gil-Martín et Marco Raoul Marini, "
        "Zenodo record 18528034, DOI [10.5281/zenodo.18528034](https://doi.org/10.5281/zenodo.18528034).\n\n"
        "Licence indiquée par Zenodo : [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). "
        "Les classes sont remappées pour entraîner `pothole_damage` et `manhole`; "
        "les annotations `crack` sont ignorées. Les groupes de capture du 26 février 2025 "
        "sont gardés pour la validation, et le groupe `vlcsnap-00xxx` pour le test final.\n\n"
        "Les images `pulsegraph_*` proviennent du jeu déjà présent `data/vision/road_damage_v2`; "
        "elles sont conservées uniquement dans train.\n",
        encoding="utf-8",
    )
    for split in ("train", "val", "test"):
        image_count = len(list((TARGET / "images" / split).glob("*.jpg")))
        label_files = list((TARGET / "labels" / split).glob("*.txt"))
        pothole_count = manhole_count = negative_count = 0
        for label_path in label_files:
            labels = [line.split() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            pothole_count += sum(row[0] == "0" for row in labels)
            manhole_count += sum(row[0] == "1" for row in labels)
            negative_count += int(not labels)
        print(
            f"{split}: {image_count} images, {pothole_count} nids-de-poule, "
            f"{manhole_count} plaques, {negative_count} images négatives"
        )
    print(f"Configuration prête : {yaml_path}")


if __name__ == "__main__":
    main()
