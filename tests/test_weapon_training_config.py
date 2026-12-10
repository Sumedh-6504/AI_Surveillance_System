from pathlib import Path
import pytest
import yaml
from research.train_weapon_detector import validate_dataset_yaml

def test_dataset_yaml_requires_both_weapon_classes(tmp_path: Path):
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump({"train": "images/train", "val": "images/val", "names": ["firearm", "knife"]}), encoding="utf-8")
    assert validate_dataset_yaml(path)["names"] == {0: "firearm", 1: "knife"}

def test_dataset_yaml_rejects_missing_knife_class(tmp_path: Path):
    path = tmp_path / "data.yaml"
    path.write_text(yaml.safe_dump({"names": ["firearm"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="knife"):
        validate_dataset_yaml(path)
