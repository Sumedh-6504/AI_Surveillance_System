from types import SimpleNamespace
import pytest
from research.weapon_detection import WeaponDetector

class FakeValue:
    def __init__(self, value): self.value = value
    def item(self): return self.value
class FakeCoords:
    def tolist(self): return [10, 20, 100, 160]
class FakeBox:
    def __init__(self, class_id, confidence=0.9):
        self.cls, self.conf, self.xyxy = FakeValue(class_id), FakeValue(confidence), [FakeCoords()]
class FakeModel:
    names = {0: "person", 1: "gun", 2: "knife"}
    def predict(self, source, **kwargs):
        return [SimpleNamespace(boxes=[FakeBox(0), FakeBox(1), FakeBox(2)])]

def test_detector_returns_only_firearm_and_knife_detections():
    detector = WeaponDetector("unused.pt", model=FakeModel())
    detections = detector.detect(object())
    assert [item.label for item in detections] == ["firearm", "knife"]
    assert detections[0].confidence == pytest.approx(0.9)
    assert detections[0].xyxy == (10.0, 20.0, 100.0, 160.0)

def test_detector_rejects_checkpoint_without_both_weapon_classes():
    with pytest.raises(ValueError, match="knife"):
        WeaponDetector("unused.pt", model=SimpleNamespace(names={0: "person", 1: "gun"}))

def test_detector_rejects_invalid_confidence():
    with pytest.raises(ValueError, match="confidence"):
        WeaponDetector("unused.pt", confidence=0, model=FakeModel())
