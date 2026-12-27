"""Generate an OmniDreams video from an initial image and Ludus condition frames."""

import argparse
import gc
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from flashdreams.infra.config import derive_config
from huggingface_hub import hf_hub_download, snapshot_download
from omnidreams.config import OMNIDREAMS_PIPELINE_CONFIG
from PIL import Image

BLOCKS = [(0, 5), (5, 13), (13, 21), (21, 29)]


def load_pipeline(device="cuda:0"):
    checkpoint = hf_hub_download(
        "nvidia/omni-dreams-models",
        "single_view/2b_res720p_30fps_i2v_hdmap_distilled.pt",
        revision="253701787e2f99efec31aaab665d0d9e0cc1eb4a",
    )
    text_encoder = snapshot_download(
        "nvidia/Cosmos-Reason1-7B",
        revision="3210bec0495fdc7a8d3dbb8d58da5711eab4b423",
        allow_patterns=["*.json", "*.safetensors", "*.txt"],
    )
    vae, tae = (
        hf_hub_download(
            "lightx2v/Autoencoders",
            filename,
            revision="02cbfd1a0a336bbd87da49fd8cc155ed11ff123e",
        )
        for filename in ("lightvaew2_1.pth", "lighttaew2_1.pth")
    )
    no_graph = {"use_cuda_graph": False, "use_compile": False}
    config = derive_config(
        OMNIDREAMS_PIPELINE_CONFIG,
        text_encoder={"model_name": text_encoder, "run_on_cpu": False},
        image_encoder={"checkpoint_path": vae, **no_graph},
        encoder={"checkpoint_path": vae, **no_graph},
        decoder={"checkpoint_path": tae, **no_graph},
        diffusion_model={
            "transformer": {
                "checkpoint_path": checkpoint,
                "use_cuda_graph": False,
                "compile_network": False,
            }
        },
    )
    torch.manual_seed(42)
    return config.setup().to(device).eval()


def read_frames(paths, device):
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(np.asarray(image.convert("RGB"), dtype=np.uint8))
    stack = np.stack(images)
    tensor = torch.from_numpy(stack).permute(0, 3, 1, 2)[None, None].contiguous()
    return tensor.to(device, dtype=torch.bfloat16) / 127.5 - 1.0


def generate_frames(pipe, request, directory, device):
    seed = request["seed"]
    torch.manual_seed(seed)
    pipe.diffusion_model.rng.manual_seed(seed)
    image = read_frames([request["image"]], device)
    cache = pipe.initialize_cache(
        text=[[request["prompt"]]], image=image, view_names=["front"]
    )
    condition_dir = Path(request["condition"])
    for block, (start, stop) in enumerate(BLOCKS):
        condition = read_frames(
            (condition_dir / f"condition_{i:03d}.png" for i in range(start, stop)),
            device,
        )
        frames = pipe.generate(autoregressive_index=block, input=condition, cache=cache)
        if (
            tuple(frames.shape) != (1, 1, stop - start, 3, 704, 1280)
            or not torch.isfinite(frames).all()
        ):
            raise ValueError(f"Invalid OmniDreams output in block {block}")
        pixels = (
            ((frames.clamp(-1, 1) + 1) * 127.5)
            .round()
            .to(torch.uint8)
            .detach()
            .cpu()[0, 0]
        )
        for index, frame in enumerate(pixels, start):
            Image.fromarray(frame.permute(1, 2, 0).numpy()).save(
                directory / f"frame_{index:03d}.png"
            )
        pipe.finalize(autoregressive_index=block, cache=cache)
        del condition, frames, pixels
        torch.get_device_module(device).empty_cache()


def main(*, device="cuda:0", ffmpeg="ffmpeg"):
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--requests", type=Path)
    sources.add_argument("--image")
    parser.add_argument(
        "--condition", help="Directory of numbered Ludus condition PNGs"
    )
    parser.add_argument("--output")
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if not (args.condition and args.prompt and args.output):
            parser.error("--image requires --condition, --prompt and --output")
        requests = [vars(args)]

    device = torch.device(device)
    pipe = load_pipeline(device)
    for request in requests:
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory() as temporary:
            frames = Path(temporary)
            generate_frames(pipe, request, frames, device)
            gc.collect()
            torch.get_device_module(device).empty_cache()
            subprocess.run(
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-framerate",
                    "30",
                    "-i",
                    frames / "frame_%03d.png",
                    "-frames:v",
                    "29",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "18",
                    "-movflags",
                    "+faststart",
                    output,
                ],
                check=True,
            )


if __name__ == "__main__":
    main()
