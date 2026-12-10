# Weapon detection: firearms and knives

This is a detection-only module for visible firearm and knife objects. It does not infer intent, possession, threat, or illegal activity; detections are candidates for human review. Occlusion, distance, lighting, replicas, tools and visually similar objects can cause errors.

## Checkpoint requirement

Supply a custom Ultralytics YOLO checkpoint with both a firearm class (firearm, gun, pistol, handgun, rifle, weapon) and knife class (knife, dagger, blade). Standard COCO weights are not a weapon detector. The repository does not include trained weapon weights, and inference fails clearly if the checkpoint is missing or either class is absent.

## Install (PowerShell)

~~~powershell
python -m pip install -r requirements-weapon.txt
~~~

Install a compatible PyTorch build for the target CPU/CUDA hardware using the official PyTorch selector.

## Dataset format

The dataset must contain bounding-box annotations for both classes; action labels from a video action-recognition dataset are not bounding boxes.

~~~yaml
path: data/weapon_detection
train: images/train
val: images/val
test: images/test
names:
  0: firearm
  1: knife
~~~

Keep train/validation/test videos disjoint and include hard negatives. Verify dataset provenance and license before use.

## Train

~~~powershell
python -m research.train_weapon_detector --data "data/weapon_detection/data.yaml" --base-model yolov8n.pt --epochs 100 --imgsz 640 --batch 4 --device 0
~~~

Use --device cpu for CPU training (slower). Review Ultralytics and pretrained-weight licenses before redistribution.

## Infer on a video

~~~powershell
python -m research.weapon_detection --source "videos/test_video.mp4" --weights "runs/weapon/firearm_knife_yolov8/weights/best.pt" --device cpu --confidence 0.35 --output "results/weapon_test.mp4"
~~~

The output is annotated. Console output includes frame, class and confidence.

## Evaluation

The included tests validate the software interface using a fake model; they do not measure accuracy. Evaluate a trained checkpoint on a held-out test set and report per-class precision, recall, AP/mAP, confusion matrix, threshold, resolution, data provenance, checkpoint hash, hardware and FPS. Do not report test-set tuning as independent evaluation.
