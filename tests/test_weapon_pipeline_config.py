from pathlib import Path

from src.config import load_config


def test_weapon_detection_is_disabled_by_default():
    config = load_config("configs/default.yaml")
    assert config.weapon_detection.enabled is False
    assert config.weapon_detection.model_path == "models/weapon_best.pt"
    assert config.weapon_detection.confidence_threshold == 0.35


def test_weapon_detection_config_can_be_enabled(tmp_path: Path):
    import yaml

    source = Path("configs/default.yaml")
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    data["weapon_detection"]["enabled"] = True
    data["weapon_detection"]["model_path"] = "models/custom.pt"
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(data), encoding="utf-8")

    config = load_config(str(config_path))
    assert config.weapon_detection.enabled is True
    assert config.weapon_detection.model_path == "models/custom.pt"
