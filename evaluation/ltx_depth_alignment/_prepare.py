"""Build relative-depth guides from the first 33 frames of the author clip."""

import json
from itertools import islice
from pathlib import Path
from urllib.request import urlretrieve

import av
import numpy as np
import torch
from depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
from depthcrafter.unet import DiffusersUNetSpatioTemporalConditionModelDepthCrafter
from huggingface_hub import snapshot_download
from PIL import Image

FIXTURE = Path(__file__).with_name("fixture.json")


def main(device="cuda"):
    fixture = json.loads(FIXTURE.read_text())
    output = Path("/outputs")
    video = output / "buildings.mp4"
    urlretrieve(fixture["source_video"], video)
    with av.open(str(video)) as container:
        frames = [
            np.asarray(
                frame.to_image()
                .convert("RGB")
                .resize((896, 512), Image.Resampling.LANCZOS),
                dtype=np.float32,
            )
            / 255.0
            for frame in islice(container.decode(video=0), fixture["frames"])
        ]
    if len(frames) != fixture["frames"]:
        raise ValueError(f"{video} has only {len(frames)} frames")

    unet = DiffusersUNetSpatioTemporalConditionModelDepthCrafter.from_pretrained(
        snapshot_download(**fixture["depthcrafter"]),
        torch_dtype=torch.float16,
    )
    pipeline = DepthCrafterPipeline.from_pretrained(
        snapshot_download(**fixture["video_diffusion"]),
        unet=unet,
        torch_dtype=torch.float16,
        variant="fp16",
    )
    pipeline.enable_attention_slicing()
    pipeline.enable_model_cpu_offload(device=device)

    images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2)
    generator = torch.Generator(device=device).manual_seed(fixture["seed"])
    with torch.inference_mode():
        depth = pipeline(
            images.to(device, dtype=torch.float16),
            height=512,
            width=896,
            guidance_scale=1.0,
            num_inference_steps=5,
            window_size=110,
            overlap=25,
            output_type="pt",
            track_time=False,
            generator=generator,
        ).frames[0]
        depth = depth.sum(dim=1) / depth.shape[1]
        low, high = depth.min(), depth.max()
        depth = ((depth - low) / (high - low + 1e-8)).cpu().numpy()

    guides = output / "guides"
    guides.mkdir(exist_ok=True)
    for index, frame in enumerate(depth):
        pixels = (np.clip(frame, 0.0, 1.0) * 255).round().astype(np.uint8)
        image = Image.fromarray(pixels).convert("RGB")
        image.resize((576, 320), Image.Resampling.LANCZOS).save(
            guides / f"guide_{index:03d}.png"
        )


if __name__ == "__main__":
    main()
