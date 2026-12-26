from diffusers import PNDMScheduler

from tianyi.models.stable_diffusion import load_single_file
from tianyi.platforms.Ascend_910B.stable_diffusion import main


def load_pipeline(config, device):
    clip = {
        "repo_id": "unsloth/FLUX.1-schnell",
        "revision": "9df3faa7ae3b6ddf0b2b69bb78616372897cc65c",
    }
    return load_single_file(
        dict(config, clip=clip, clip_in_root=False),
        device=device,
        scheduler_class=PNDMScheduler,
    )


if __name__ == "__main__":
    main("ffxiv_cinematic_style", load_pipeline)
