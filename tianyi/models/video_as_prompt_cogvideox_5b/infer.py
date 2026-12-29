"""Generate image-conditioned motion with Video-As-Prompt CogVideoX-5B."""

from pathlib import Path

from tianyi.models.video_as_prompt import run_cli


def load_pipeline(checkpoint, *, device="cuda"):
    import torch
    from diffusers import (
        AutoencoderKLCogVideoX,
        CogVideoXImageToVideoMOTPipeline,
        CogVideoXTransformer3DMOTModel,
    )

    vae = AutoencoderKLCogVideoX.from_pretrained(
        checkpoint, subfolder="vae", torch_dtype=torch.bfloat16
    )
    transformer = CogVideoXTransformer3DMOTModel.from_pretrained(
        checkpoint, subfolder="transformer", torch_dtype=torch.bfloat16
    )
    pipe = CogVideoXImageToVideoMOTPipeline.from_pretrained(
        checkpoint, vae=vae, transformer=transformer, torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload(device=device)
    return pipe


if __name__ == "__main__":
    run_cli(Path(__file__).with_name("config.json"), load_pipeline)
