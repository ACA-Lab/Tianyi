"""Restore ordered video frames with Stream-DiffVSR."""

import argparse
import json
from pathlib import Path

import torch
from accelerate.utils import set_seed
from diffusers import ControlNetModel, DDIMScheduler, UNet2DConditionModel
from huggingface_hub import snapshot_download
from PIL import Image
from pipeline.stream_diffvsr_pipeline import StreamDiffVSRPipeline
from temporal_autoencoder.autoencoder_tiny import TemporalAutoencoderTiny
from torchvision.models.optical_flow import Raft_Large_Weights, raft_large

CONFIG = Path(__file__).with_name("config.json")


def load_model(checkpoint, device="cuda"):
    weights = snapshot_download(**checkpoint)
    model = StreamDiffVSRPipeline.from_pretrained(
        weights,
        controlnet=ControlNetModel.from_pretrained(weights, subfolder="controlnet"),
        unet=UNet2DConditionModel.from_pretrained(weights, subfolder="unet"),
        vae=TemporalAutoencoderTiny.from_pretrained(weights, subfolder="vae"),
        scheduler=DDIMScheduler.from_pretrained(weights, subfolder="scheduler"),
    ).to(device)
    flow = raft_large(weights=Raft_Large_Weights.C_T_SKHT_V2).to(device).eval()
    return model, flow.requires_grad_(False)


def restore_sequence(model, flow, sequence, output, seed, sampling, seed_rng=set_seed):
    seed_rng(seed)
    paths = sorted(sequence.glob("*.png"))
    frames = []
    for path in paths:
        with Image.open(path) as image:
            frames.append(image.convert("RGB"))
    result = model("", frames, of_model=flow, **sampling)
    output.mkdir(parents=True, exist_ok=True)
    for path, frame in zip(paths, result.images, strict=True):
        frame[0].save(output / path.name)


def main(device="cuda", prepare_model=None, seed_rng=set_seed):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Directory containing one PNG folder per clip",
    )
    parser.add_argument("--output", type=Path, default=Path("/outputs/restored"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()

    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    config = json.loads(args.config.read_text())
    model, flow = load_model(config["checkpoint"], device)
    if prepare_model is not None:
        prepare_model(model)
    clips = sorted(path for path in args.input.iterdir() if path.is_dir())
    for position, sequence in enumerate(clips):
        restore_sequence(
            model,
            flow,
            sequence,
            args.output / sequence.name,
            args.seed + position,
            config["sampling"],
            seed_rng,
        )


if __name__ == "__main__":
    main()
