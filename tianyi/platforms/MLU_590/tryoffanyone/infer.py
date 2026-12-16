"""Extract a garment from a person image and a clothing mask."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_mlu  # noqa: F401
from diffusers.image_processor import VaeImageProcessor
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from src.model.pipeline import TryOffAnyone
from src.preprocessing import background_whitening
from transformers import pipeline

MODEL_REPO = "ixarchakos/tryOffAnyone"
MODEL_REVISION = "141ca652718a1414908b68cee1f0fc55d72d8cec"
WIDTH, HEIGHT = 384, 512


def load_segmenter(snapshot):
    # The custom RMBG pipeline overrides the requested device with CUDA or CPU.
    with TemporaryDirectory() as directory:
        root = Path(directory) / "rmbg_mlu"
        root.mkdir()
        for path in Path(snapshot).iterdir():
            if path.name != "MyPipe.py":
                (root / path.name).symlink_to(path)
        source = (Path(snapshot) / "MyPipe.py").read_text()
        source = source.replace("from skimage import io", "").replace(
            '"cuda:0" if torch.cuda.is_available() else "cpu"', '"mlu:0"'
        )
        (root / "MyPipe.py").write_text(source)
        return pipeline(
            "image-segmentation",
            model=str(root),
            trust_remote_code=True,
            device="mlu:0",
        )


def load_models():
    checkpoint = hf_hub_download(
        MODEL_REPO, "model.safetensors", revision=MODEL_REVISION
    )
    base = snapshot_download(
        "stable-diffusion-v1-5/stable-diffusion-inpainting",
        revision="8a4288a76071f7280aedbdb3253bdb9e9d5d84bb",
        allow_patterns=[
            "scheduler/scheduler_config.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.bin",
        ],
    )
    vae = snapshot_download(
        "stabilityai/sd-vae-ft-mse",
        revision="31f26fdeee1355a5c34592e401dd41e45d25a493",
        allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"],
    )
    rmbg = snapshot_download(
        "briaai/RMBG-1.4",
        revision="2ceba5a5efaec153162aedea169f76caf9b46cf8",
        allow_patterns=["*.json", "*.py", "model.safetensors"],
    )
    extractor = TryOffAnyone(base, vae, checkpoint)
    return extractor, load_segmenter(rmbg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image")
    inputs.add_argument("--requests", type=Path)
    parser.add_argument("--mask")
    parser.add_argument("--output")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if not args.mask or not args.output:
            parser.error("--image requires --mask and --output")
        requests = [
            {"image": [args.image, args.mask], "output": args.output, "seed": args.seed}
        ]

    extractor, segmenter = load_models()
    image_processor = VaeImageProcessor(vae_scale_factor=8)
    mask_processor = VaeImageProcessor(
        vae_scale_factor=8,
        do_normalize=False,
        do_binarize=True,
        do_convert_grayscale=True,
    )
    for request in requests:
        image_path, mask_path = request["image"]
        with Image.open(image_path) as source:
            image = source.convert("RGB").resize((WIDTH, HEIGHT))
            image = image_processor.preprocess(image, HEIGHT, WIDTH)[0]
        with Image.open(mask_path) as source:
            mask = source.resize((WIDTH, HEIGHT))
            mask = mask_processor.preprocess(mask, HEIGHT, WIDTH)[0]
        generator = torch.Generator(device="mlu:0").manual_seed(request["seed"])
        garment = extractor(image, mask, 50, 2.5, HEIGHT, WIDTH, generator)[0]
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        background_whitening(segmenter(garment), WIDTH, HEIGHT).save(output)


if __name__ == "__main__":
    main()
