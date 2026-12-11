"""Generate videos with the eight-step AnimateDiff-Lightning adapter."""

from pathlib import Path

from tianyi.models.modelscope_files import download_files
from tianyi.models.video_diffusion import run_cli


def load_pipeline(config, device="cuda"):
    import torch
    from diffusers import AnimateDiffPipeline, EulerDiscreteScheduler, MotionAdapter
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    motion_file = hf_hub_download(**config["motion"])
    adapter = MotionAdapter().to(device, torch.float16)
    adapter.load_state_dict(load_file(motion_file, device=device))
    pipe = AnimateDiffPipeline.from_pretrained(
        download_files(**config["base"]),
        motion_adapter=adapter,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
        local_files_only=True,
    )
    pipe.scheduler = EulerDiscreteScheduler.from_config(
        pipe.scheduler.config, timestep_spacing="trailing", beta_schedule="linear"
    )
    pipe.enable_vae_slicing()
    return pipe


if __name__ == "__main__":
    run_cli(load_pipeline, Path(__file__).with_name("config.json"))
