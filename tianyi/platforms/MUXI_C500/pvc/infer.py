"""Generate figurine images with PVC v2."""

from pathlib import Path

import torch
from diffusers import DPMSolverMultistepScheduler
from transformers import CLIPTextModel

from tianyi.models.stable_diffusion import load_pipeline as load_sd
from tianyi.models.text_to_image import run_cli
from tianyi.platforms.MUXI_C500.scaled_linear import ScheduleAlphas


def load_pipeline(config):
    checkpoint = config["checkpoint"]
    repo = checkpoint["repo_id"]
    revision = checkpoint["revision"]
    scheduler = DPMSolverMultistepScheduler.from_pretrained(
        repo,
        revision=revision,
        subfolder="scheduler",
        algorithm_type="dpmsolver++",
        solver_order=2,
        use_karras_sigmas=True,
    )
    scheduler.alphas_cumprod = scheduler.alphas_cumprod.as_subclass(ScheduleAlphas)
    # Eager attention preserves CLIP's causal mask on C500.
    text_encoder = CLIPTextModel.from_pretrained(
        repo,
        revision=revision,
        subfolder="text_encoder",
        torch_dtype=torch.float16,
        use_safetensors=False,
        attn_implementation="eager",
    )
    return load_sd(config, scheduler=scheduler, text_encoder=text_encoder)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        allow_negative_prompt=True,
    )
