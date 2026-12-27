import shutil, yaml
from pathlib import Path
from huggingface_hub import snapshot_download

BASE_DIR = Path("data/vision/road_damage")
for split in ("train", "val"):
    (BASE_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
    (BASE_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

repo_dir = Path(snapshot_download(repo_id="Ryukijano/Pothole-detection-Yolov8", repo_type="dataset"))
print(f"Cache local trouve : {repo_dir}")

def copy_yolo_split(src_sub: str, target_split: str):
    img_dir = repo_dir / src_sub / "images"
    lbl_dir = repo_dir / src_sub / "labels"
    if not img_dir.exists():
        img_dir = repo_dir / src_sub
        lbl_dir = repo_dir / src_sub
    count = 0
    for img_path in sorted(img_dir.glob("*.jpg")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists() and lbl_path.stat().st_size > 0:
            lines = [f"0 {' '.join(ln.split()[1:])}" for ln in lbl_path.read_text().splitlines() if len(ln.split()) >= 5]
            if lines:
                shutil.copy2(img_path, BASE_DIR / "images" / target_split / img_path.name)
                (BASE_DIR / "labels" / target_split / f"{img_path.stem}.txt").write_text("\n".join(lines) + "\n")
                count += 1
    print(f"Split {target_split} pret : {count} images + labels YOLO.")

copy_yolo_split("train", "train")
val_folder = "valid" if (repo_dir / "valid").exists() else ("validation" if (repo_dir / "validation").exists() else "test")
copy_yolo_split(val_folder, "val")

yaml_path = BASE_DIR / "data.yaml"
yaml_path.write_text(yaml.safe_dump({
    "path": str(BASE_DIR.resolve()),
    "train": "images/train",
    "val": "images/val",
    "names": {0: "road_anomaly"},
}))
print(f"Configuration YOLO prete : {yaml_path}")
