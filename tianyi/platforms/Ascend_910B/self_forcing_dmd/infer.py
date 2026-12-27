"""Generate video with the Self-Forcing DMD EMA checkpoint on Ascend 910B."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from omegaconf import OmegaConf

from tianyi.models.video_diffusion import read_requests
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import PhiloxNoise
from tianyi.platforms.Ascend_910B.wan import write_video


def load_pipeline(recipe, device):
    from pipeline import CausalInferencePipeline

    source = Path("/opt/tianyi/self-forcing")
    config = OmegaConf.merge(
        OmegaConf.load(source / "configs/default_config.yaml"),
        OmegaConf.load(source / recipe["sampling"]["author_config"]),
    )
    checkpoint = hf_hub_download(**recipe["checkpoint"])
    wan = snapshot_download(**recipe["wan"])

    # The author pipeline loads Wan weights relative to the working directory.
    cwd = Path.cwd()
    with TemporaryDirectory() as work:
        models = Path(work) / "wan_models"
        models.mkdir()
        (models / "Wan2.1-T2V-1.3B").symlink_to(wan, target_is_directory=True)
        try:
            os.chdir(work)
            pipe = CausalInferencePipeline(config, device=device)
        finally:
            os.chdir(cwd)

    state = torch.load(checkpoint, map_location="cpu")
    pipe.generator.load_state_dict(state["generator_ema"], strict=True)
    del state
    pipe.to(dtype=torch.bfloat16)
    for module in (pipe.text_encoder, pipe.generator, pipe.vae):
        module.to(device=device)
    return pipe


def main():
    requests = read_requests(__doc__)
    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ["XFORMERS_DISABLED"] = "1"
    use_fp32()
    torch.set_grad_enabled(False)
    device = torch.device("npu:0")
    config = Path(__file__).resolve().parents[3] / "models/self_forcing_dmd/config.json"
    recipe = json.loads(config.read_text())
    pipe = load_pipeline(recipe, device)
    shape = (1, recipe["sampling"]["latent_frames"], 16, 60, 104)
    for request in requests:
        pipe.kv_cache1 = pipe.crossattn_cache = None
        noise = PhiloxNoise(request["seed"])
        pipe.randn_like = noise.like
        video, _ = pipe.inference(
            noise=noise(shape, device=device, dtype=torch.bfloat16),
            text_prompts=[request["prompt"]],
            return_latents=True,
            initial_latent=None,
            low_memory=False,
        )
        rgb = (video[0].permute(0, 2, 3, 1).cpu() * 255).to(torch.uint8)
        pipe.vae.model.clear_cache()
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        write_video(output, rgb, fps=16)


if __name__ == "__main__":
    main()
