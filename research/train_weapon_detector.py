"""Train a YOLO detector on a licensed, YOLO-formatted firearm/knife dataset."""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Any
import yaml
from research.weapon_detection import WeaponDetector

def validate_dataset_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError("Dataset YAML must define 'names'.")
    names = data["names"]
    if isinstance(names, list):
        names = dict(enumerate(names))
    if not isinstance(names, dict):
        raise ValueError("'names' must be a list or mapping.")
    WeaponDetector._resolve_weapon_classes(names)
    data["names"] = {int(k): str(v) for k, v in names.items()}
    return data

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--base-model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--project", default="runs/weapon")
    parser.add_argument("--name", default="firearm_knife_yolov8")
    args = parser.parse_args()
    data_path = Path(args.data)
    validate_dataset_yaml(data_path)
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("Install with: pip install -r requirements-weapon.txt") from exc
    model = YOLO(args.base_model)
    result = model.train(data=str(data_path), epochs=args.epochs, imgsz=args.imgsz,
                         batch=args.batch, device=args.device, project=args.project, name=args.name)
    best = Path(result.save_dir) / "weights" / "best.pt"
    if not best.is_file():
        raise RuntimeError(f"Training finished but checkpoint not found: {best}")
    WeaponDetector(best, model=YOLO(str(best)))
    print(f"Trained checkpoint: {best}. Evaluate on a held-out, video-disjoint test set.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
