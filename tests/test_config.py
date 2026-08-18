from ctp import config


def test_taste_classes_are_the_five_targets_in_alphabetical_order():
    assert config.TASTE_CLASSES == ["bitter", "sour", "sweet", "tasteless", "umami"]


def test_class_taste_map_covers_every_target_class_and_nothing_else():
    assert set(config.CLASS_TASTE_MAP.values()) == set(config.TASTE_CLASSES)
    assert "Saltiness" not in config.CLASS_TASTE_MAP
    assert "Multitaste" not in config.CLASS_TASTE_MAP
    assert "Non-sweetness" not in config.CLASS_TASTE_MAP
    assert "Miscellaneous" not in config.CLASS_TASTE_MAP


def test_seed_is_fixed():
    assert config.SEED == 42


def test_paths_are_anchored_at_the_repository_root():
    assert (config.PROJECT_ROOT / "pyproject.toml").exists()
    assert config.RAW_DIR == config.PROJECT_ROOT / "data" / "raw"
    assert config.SPLITS_DIR == config.PROJECT_ROOT / "data" / "splits"
