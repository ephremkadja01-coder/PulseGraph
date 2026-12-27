import shutil
from pathlib import Path

import torch
import yaml
from huggingface_hub import snapshot_download
from ultralytics import YOLO


BASE_DIR = Path("data/vision/road_damage_v2")

def import_split(repo_dir: Path, src_sub: str, target_split: str, prefix: str) -> int:
    img_dir = repo_dir / src_sub / "images"
    lbl_dir = repo_dir / src_sub / "labels"
    if not img_dir.exists():
        img_dir, lbl_dir = repo_dir / src_sub, repo_dir / src_sub

    count = 0
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists() and lbl_path.stat().st_size > 0:
            lines = [
                f"0 {' '.join(line.split()[1:])}"
                for line in lbl_path.read_text().splitlines()
                if len(line.split()) >= 5
            ]
            if lines:
                new_name = f"{prefix}_{img_path.name}"
                image_target = BASE_DIR / "images" / target_split / new_name
                if image_target.exists():
                    image_target.chmod(image_target.stat().st_mode | 0o200)
                shutil.copyfile(img_path, image_target)
                (
                    BASE_DIR / "labels" / target_split / f"{prefix}_{img_path.stem}.txt"
                ).write_text("\n".join(lines) + "\n")
                count += 1
    return count


def main() -> None:
    for split in ("train", "val"):
        (BASE_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (BASE_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    repo_dir = Path(
        snapshot_download(
            repo_id="Ryukijano/Pothole-detection-Yolov8",
            repo_type="dataset",
        )
    )
    n_tr = import_split(repo_dir, "train", "train", "tr")
    if (repo_dir / "test").exists():
        n_tr += import_split(repo_dir, "test", "train", "ts")
    val_sub = "valid" if (repo_dir / "valid").exists() else "validation"
    n_va = import_split(repo_dir, val_sub, "val", "va")
    print(f"Dataset v2 prêt : {n_tr} images train | {n_va} images val")

    yaml_path = BASE_DIR / "data.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "path": str(BASE_DIR.resolve()),
                "train": "images/train",
                "val": "images/val",
                "names": {0: "pothole_damage"},
            }
        )
    )

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO("yolo11s.pt")
    model.train(
        data=str(yaml_path),
        epochs=40,
        imgsz=640,
        batch=8,
        device=device,
        workers=2,
        amp=False,
        patience=12,
        mosaic=1.0,
        mixup=0.15,
        hsv_v=0.4,
        project=str((Path.cwd() / "runs" / "vision").resolve()),
        name="pulsegraph_surface_v2",
        exist_ok=True,
    )

    best_src = Path("runs/vision/pulsegraph_surface_v2/weights/best.pt")
    best_dst = Path("models/vision/road_surface_v2.pt")
    if best_src.exists():
        best_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, best_dst)
        print(f"Checkpoint v2 sauvegardé : {best_dst}")


if __name__ == "__main__":
    main()
