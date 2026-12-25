"""
Tests that the models are complete and their files downloaded.
"""

import json
from pathlib import Path

import pytest

PACKAGE_DIRECTORY = Path(__file__).parent.parent
WEIGHTS_DIRECTORY = PACKAGE_DIRECTORY / "weights"
WEIGHTS_FILES = sorted(
    path
    for suffix in ("*.pt", "*.safetensors")
    for path in WEIGHTS_DIRECTORY.rglob(suffix)
)
MODEL_DIRECTORIES = sorted(
    path for path in WEIGHTS_DIRECTORY.iterdir() if path.is_dir()
)


@pytest.mark.parametrize("weights_file", WEIGHTS_FILES, ids=lambda path: path.name)
def test_weights_are_downloaded(weights_file: Path) -> None:
    """
    Without ``git lfs pull``, a small text file stands in for the weights.
    """
    with weights_file.open("rb") as file:
        start = file.read(64)

    assert not start.startswith(b"version https://git-lfs")


@pytest.mark.parametrize("directory", MODEL_DIRECTORIES, ids=lambda path: path.name)
def test_model_directory_is_complete(directory: Path) -> None:
    """
    A Transformers model needs its configuration and its weights.
    """
    assert {path.name for path in directory.iterdir()} == {
        "config.json",
        "model.safetensors",
    }


def test_every_yolo_model_has_class_names() -> None:
    """
    Every YOLO model has a class names file, and every class names file a model.
    """
    models = {path.stem for path in WEIGHTS_DIRECTORY.glob("*.pt")}
    class_names = {
        path.stem.removeprefix("id2name_"): json.loads(path.read_text())
        for path in (PACKAGE_DIRECTORY / "data" / "json").glob("id2name_*.json")
    }

    assert models == set(class_names)
    assert all(class_names.values())
