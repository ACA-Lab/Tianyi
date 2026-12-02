"""Prepare Yahoo's soft background masks with the original CPU Remover."""

import hashlib
import json
from pathlib import Path

import torch
from PIL import ImageOps
from torch.hub import download_url_to_file, get_dir
from transparent_background import Remover

from tianyi.models.image_to_image import run_cli
from tianyi.models.yahoo_photo_background.images import mask_path, prepare_image


def load_predictor(config):
    torch.set_num_threads(8)
    checkpoint = config["mask_predictor"]
    path = (
        Path(get_dir())
        / "checkpoints"
        / "transparent-background-1.2.12"
        / "ckpt_base.pth"
    )
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(
            checkpoint["url"], str(path), hash_prefix=checkpoint["sha256"]
        )
    expected = json.loads(Path(__file__).with_name("imgedit50_masks.json").read_text())
    return Remover(mode="base", device="cpu", ckpt=str(path)), expected


def prepare(predictor, request, sampling):
    remover, expected = predictor
    path = Path(request["image"])
    source = prepare_image(path)
    foreground = remover.process(source, type="map").convert("RGB")
    mask = ImageOps.invert(foreground)
    source_key = hashlib.sha256(path.read_bytes()).hexdigest()
    if (
        source_key in expected
        and hashlib.sha256(mask.tobytes()).hexdigest() != expected[source_key]
    ):
        raise ValueError(
            f"CPU Remover output differs from the frozen ImgEdit50 mask for {path.name}"
        )
    output = mask_path(request)
    output.parent.mkdir(parents=True, exist_ok=True)
    mask.save(output)


if __name__ == "__main__":
    run_cli(load_predictor, prepare, Path(__file__).with_name("config.json"), __doc__)
