"""Load the ERNIE Image pipeline and seed its stochastic prompt enhancer."""

from functools import wraps

import torch
from diffusers import ErnieImagePipeline
from huggingface_hub import snapshot_download


def load_pipeline(config, *, device="cuda", upcast_vae=False):
    torch.set_num_threads(8)
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    placement = {}
    if device == "cuda" and "max_memory_per_gpu" in config:
        placement = {
            "device_map": "balanced",
            "max_memory": dict(enumerate(config["max_memory_per_gpu"])),
        }
    pipe = ErnieImagePipeline.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.bfloat16, **placement
    )
    if config.get("upcast_vae", upcast_vae):
        pipe.vae.float()
        pipe.vae.register_to_config(force_upcast=False)
        decode = pipe.vae.decode

        @wraps(decode)
        def decode_float32(latents, *args, **kwargs):
            return decode(latents.float(), *args, **kwargs)

        pipe.vae.decode = decode_float32
    pipe.vae.enable_tiling()
    if device == "cuda":
        if not placement:
            pipe.enable_model_cpu_offload()
        rng = torch.cuda
    else:
        pipe.to(device)
        rng = getattr(torch, torch.device(device).type)

    def generate(*, prompt, generator, **sampling):
        # Prompt enhancement draws from the global RNG independently of the latent generator.
        seed = generator.initial_seed()
        torch.manual_seed(seed)
        rng.manual_seed_all(seed)
        return pipe(prompt=prompt, generator=generator, **sampling)

    return generate
