"""Generate single-shot videos with the author's ShotStream causal pipeline."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from einops import rearrange
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf
from pipeline import CausalInferenceArPipeline
from torch.utils.data import default_collate
from utils.misc import set_seed

from tianyi.models.video_diffusion import read_requests


def prepare_shot(prompt, frames):
    return default_collate(
        [
            {
                "global_captions": [""],
                "shots_captions": [[[f"shot0:{prompt}"]]],
                "shot_flag": [0] * (2 * frames - 1),
            }
        ]
    )


def load_pipeline(config, workspace, device=0):
    base = Path(snapshot_download(**config["base"]))
    checkpoint = hf_hub_download(**config["checkpoint"])
    wan_models = workspace / "wan_models"
    wan_models.mkdir()
    (wan_models / config["sampling"]["model_name"]).symlink_to(
        base, target_is_directory=True
    )
    os.chdir(workspace)
    set_seed(42)
    pipeline = CausalInferenceArPipeline(
        OmegaConf.create(config["sampling"]), device=device
    )
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    pipeline.generator.load_state_dict(weights["generator"], strict=True)
    return pipeline.to(dtype=torch.bfloat16)


def generate(pipeline, request, frames, fps, writer=None):
    if writer is None:
        from torchvision.io import write_video as writer

    set_seed(request["seed"])
    batch = prepare_shot(request["prompt"], frames)
    video = pipeline.inference(batch=batch, use_wo_rope_cache=False)
    pixels = 255.0 * rearrange(video, "b t c h w -> b t h w c").cpu()[0]
    pipeline.vae.model.clear_cache()
    output = request["output"]
    output.parent.mkdir(parents=True, exist_ok=True)
    writer(str(output), pixels, fps=fps)


def main(device=0, generate_video=generate):
    requests = read_requests(__doc__)
    for request in requests:
        request["output"] = Path(request["output"]).resolve()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    with TemporaryDirectory(prefix="shotstream-") as workspace, torch.no_grad():
        pipeline = load_pipeline(config, Path(workspace), device)
        for request in requests:
            generate_video(
                pipeline, request, config["sampling"]["num_frames"], config["fps"]
            )


if __name__ == "__main__":
    main()
