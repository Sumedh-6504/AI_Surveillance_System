"""Weapon-object detection using an explicitly supplied, trained Ultralytics YOLO checkpoint."""
from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ALIASES = {
    "firearm": {"firearm", "gun", "pistol", "handgun", "rifle", "weapon"},
    "knife": {"knife", "dagger", "blade"},
}

@dataclass(frozen=True)
class WeaponDetection:
    label: str
    confidence: float
    xyxy: tuple[float, float, float, float]

class WeaponDetector:
    """Run a custom YOLO model and return only firearm/knife detections."""
    def __init__(self, weights: str | Path, confidence: float = 0.35,
                 iou: float = 0.45, device: str | None = None,
                 model: Any | None = None) -> None:
        self.weights = Path(weights)
        if not 0.0 < confidence <= 1.0:
            raise ValueError("confidence must be in (0, 1]")
        if not 0.0 < iou <= 1.0:
            raise ValueError("iou must be in (0, 1]")
        if model is None:
            if not self.weights.is_file():
                raise FileNotFoundError(f"Weapon model checkpoint not found: {self.weights}. Supply trained firearm-and-knife weights.")
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError("Install with: pip install -r requirements-weapon.txt") from exc
            model = YOLO(str(self.weights))
        self.model, self.confidence, self.iou, self.device = model, confidence, iou, device
        self.class_ids = self._resolve_weapon_classes(getattr(model, "names", {}))

    @staticmethod
    def _resolve_weapon_classes(names: Any) -> dict[int, str]:
        if isinstance(names, list):
            names = dict(enumerate(names))
        resolved = {}
        for raw_id, raw_name in names.items():
            name = str(raw_name).strip().lower().replace("-", "_").replace(" ", "_")
            for canonical, aliases in ALIASES.items():
                if name in aliases:
                    resolved[int(raw_id)] = canonical
        missing = {"firearm", "knife"} - set(resolved.values())
        if missing:
            raise ValueError(f"Checkpoint missing classes: {', '.join(sorted(missing))}; found {list(names.values())}")
        return resolved

    def detect(self, frame: Any) -> list[WeaponDetection]:
        kwargs = {"conf": self.confidence, "iou": self.iou, "verbose": False}
        if self.device is not None:
            kwargs["device"] = self.device
        results = self.model.predict(source=frame, **kwargs)
        detections = []
        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None:
                continue
            for box in boxes:
                class_id = int(box.cls.item() if hasattr(box.cls, "item") else box.cls)
                if class_id not in self.class_ids:
                    continue
                confidence = float(box.conf.item() if hasattr(box.conf, "item") else box.conf)
                coords = box.xyxy[0]
                if hasattr(coords, "tolist"):
                    coords = coords.tolist()
                detections.append(WeaponDetection(self.class_ids[class_id], confidence, tuple(float(v) for v in coords[:4])))
        return detections

def run_video(source: str, detector: WeaponDetector, output: str) -> None:
    import cv2
    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise RuntimeError(f"Could not create output video: {destination}")
    try:
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            for item in detector.detect(frame):
                x1, y1, x2, y2 = map(int, item.xyxy)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(frame, f"{item.label} {item.confidence:.2f}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                print(f"frame={index} label={item.label} confidence={item.confidence:.3f}")
            writer.write(frame)
            index += 1
    finally:
        capture.release()
        writer.release()
    print(f"Annotated video saved to: {destination}")

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="results/weapon_detections.mp4")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()
    detector = WeaponDetector(args.weights, args.confidence, args.iou, args.device)
    run_video(args.source, detector, args.output)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
