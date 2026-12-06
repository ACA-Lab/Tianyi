"""Score how well an image matches a text prompt with ImageReward."""

import argparse
import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from tianyi_imagereward.ImageReward import ImageReward


def model_source():
    return json.loads(Path(__file__).with_name("config.json").read_text())


def load(source, *, device="cuda:0"):
    directory = Path(
        snapshot_download(
            **source, allow_patterns=["ImageReward.pt", "med_config.json"]
        )
    )
    model = ImageReward(
        device=device, med_config=str(directory / "med_config.json")
    ).to(device)
    state = torch.load(
        directory / "ImageReward.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state, strict=False)
    return model.eval()


def main(*, device="cuda:0"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()
    model = load(model_source(), device=device)
    with Image.open(args.image) as image, torch.inference_mode():
        print(model.score(args.prompt, image.convert("RGB")))


if __name__ == "__main__":
    main()
