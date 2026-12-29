"""Create a fast, capture-balanced training sample while keeping full holdouts."""

from __future__ import annotations

import re
import shutil
from collections import defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/vision/road_damage_v3"
TARGET = ROOT / "data/vision/road_damage_v3_quick"
ZENODO_FRACTION = 0.34


def group_for(path: Path) -> str:
    stem = path.stem.removeprefix("zenodo_")
    match = re.match(r"vlcsnap[-_](\d{4}-\d\d-\d\d)-?(\d\d)h", stem)
    if match:
        return f"drive_{match.group(1)}_{match.group(2)}"
    if stem.startswith("vlcsnap-"):
        return "legacy"
    match = re.match(r"(\d{8})_", stem)
    if match:
        return f"phone_{match.group(1)}"
    return f"single_{stem}"


def main() -> None:
    if not (SOURCE / "data.yaml").is_file():
        raise SystemExit(f"Dataset v3 absent : {SOURCE}")
    marker = TARGET / "ATTRIBUTION.md"
    if TARGET.exists() and not marker.is_file():
        raise SystemExit(f"Refus de réécrire un dossier sans marqueur : {TARGET}")
    if TARGET.exists():
        for subdir in (TARGET / "images", TARGET / "labels"):
            if subdir.exists():
                for path in subdir.rglob("*"):
                    if path.is_file():
                        path.unlink()
        for path in (TARGET / "data.yaml", marker):
            path.unlink(missing_ok=True)

    train_source = SOURCE / "images/train"
    pulsegraph_images = sorted(train_source.glob("pulsegraph_*.jpg"))
    zenodo_groups: dict[str, list[Path]] = defaultdict(list)
    for image in sorted(train_source.glob("zenodo_*.jpg")):
        zenodo_groups[group_for(image)].append(image)

    selected = list(pulsegraph_images)
    for group_images in zenodo_groups.values():
        group_images.sort()
        take = max(1, round(len(group_images) * ZENODO_FRACTION))
        if take == 1:
            indices = [len(group_images) // 2]
        else:
            indices = [round(index * (len(group_images) - 1) / (take - 1)) for index in range(take)]
        selected.extend(group_images[index] for index in indices)

    for split in ("train", "val", "test"):
        images = selected if split == "train" else sorted((SOURCE / "images" / split).glob("*.jpg"))
        for image in images:
            destination = TARGET / "images" / split / image.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(image, destination)
            source_label = SOURCE / "labels" / split / f"{image.stem}.txt"
            destination_label = TARGET / "labels" / split / f"{image.stem}.txt"
            destination_label.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_label, destination_label)

    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "data.yaml").write_text(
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
    shutil.copy2(SOURCE / "ATTRIBUTION.md", TARGET / "ATTRIBUTION.md")
    print(f"Train: {len(selected)} images ({len(pulsegraph_images)} PulseGraph + {len(selected) - len(pulsegraph_images)} Zenodo)")
    for split in ("val", "test"):
        print(f"{split}: {len(list((TARGET / 'images' / split).glob('*.jpg')))} images, intégralement conservées")
    print(f"Échantillon équilibré par capture : {TARGET / 'data.yaml'}")


if __name__ == "__main__":
    main()
