"""Fetch the archived SpatialGen-Testset scene from Hugging Face."""

from pathlib import Path
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

SCENE = "scene_00000"


def main():
    archive = hf_hub_download(
        "manycore-research/SpatialGen-Testset",
        repo_type="dataset",
        revision="ccd2531318107e233b66fde986904d55cda4c950",
        filename="scenes.zip",
    )
    with ZipFile(archive) as scenes:
        members = [name for name in scenes.namelist() if name.startswith(f"{SCENE}/")]
        if not members:
            raise ValueError(f"Scene {SCENE} is absent from {archive}")
        scenes.extractall(Path("/outputs/dataset"), members)


if __name__ == "__main__":
    main()
