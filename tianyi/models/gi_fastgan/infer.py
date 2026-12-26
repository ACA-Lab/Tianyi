"""Generate synthetic endoscopy images and their fourth-channel masks."""

import argparse
import json
import runpy
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image

REPO = "deepsynthbody/deepfake_gi_fastGAN"
REVISION = "5dcd21b18d67339076b41355e682ed6b5a592b45"


def load_model(*, device="cuda", prepare=None):
    config = json.loads(
        Path(hf_hub_download(REPO, "config.json", revision=REVISION)).read_text()
    )
    source = hf_hub_download(REPO, "models.py", revision=REVISION)
    checkpoint = hf_hub_download(REPO, "pytorch_model.bin", revision=REVISION)
    model = runpy.run_path(source)["Generator"](
        ngf=config["ngf"],
        nz=config["noise_dim"],
        nc=config["nc"],
        im_size=config["im_size"],
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(
        {key.removeprefix("model."): value for key, value in state.items()}
    )
    model.eval()
    if prepare:
        prepare(model)
    return model.to(device), config["noise_dim"]


@torch.inference_mode()
def generate(model, noise_dim, seed, *, draw=None):
    torch.manual_seed(seed)
    noise = (
        draw(seed, noise_dim)
        if draw
        else torch.randn(1, noise_dim, device=next(model.parameters()).device)
    )
    image, _ = model(noise)
    pixels = ((image[0].clamp(-1, 1) + 1) * 127.5).byte().cpu()
    return Image.fromarray(pixels[:3].permute(1, 2, 0).numpy()), Image.fromarray(
        pixels[3].numpy()
    )


def main(*, device="cuda", prepare=None, draw=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    model, noise_dim = load_model(device=device, prepare=prepare)
    masks = args.output_dir.with_name(f"{args.output_dir.name}_masks")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    masks.mkdir(parents=True, exist_ok=True)
    for index in range(args.count):
        image, mask = generate(model, noise_dim, args.seed + index, draw=draw)
        name = f"{index:04d}.png"
        image.save(args.output_dir / name)
        mask.save(masks / name)


if __name__ == "__main__":
    main()
