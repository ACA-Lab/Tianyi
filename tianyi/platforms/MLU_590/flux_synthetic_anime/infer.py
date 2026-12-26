"""Generate a 768 × 768 image with FLUX-SyntheticAnime on MLU590."""

from tianyi.platforms.MLU_590.flux_lora_rms_norm import run, use_cpu_rope
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    import peft.tuners.lora.model as lora_model
    import torch

    from tianyi.models.diffusion_lora import load_named_adapter

    torch.set_num_threads(4)
    lora_model.is_bnb_available = lambda: False
    lora_model.is_bnb_4bit_available = lambda: False
    pipe = load_named_adapter(config, device="mlu:0")
    return use_cpu_rope(pipe)


if __name__ == "__main__":
    run("flux_synthetic_anime", __doc__, load_pipeline, positive_radius=True)
