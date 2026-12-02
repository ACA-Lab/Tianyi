"""Load the ERNIE Image pipeline and seed its stochastic prompt enhancer."""

import torch
from diffusers import ErnieImagePipeline
from huggingface_hub import snapshot_download


def load_pipeline(config):
    torch.set_num_threads(8)
    snapshot = snapshot_download(
        **config["checkpoint"], allow_patterns=config["component_files"]
    )
    placement = {}
    if "max_memory_per_gpu" in config:
        placement = {
            "device_map": "balanced",
            "max_memory": dict(enumerate(config["max_memory_per_gpu"])),
        }
    pipe = ErnieImagePipeline.from_pretrained(
        snapshot, local_files_only=True, torch_dtype=torch.bfloat16, **placement
    )
    if not placement:
        pipe.enable_model_cpu_offload()
    pipe.vae.enable_tiling()

    def generate(*, prompt, generator, **sampling):
        # Prompt enhancement draws from the global RNG independently of the latent generator.
        seed = generator.initial_seed()
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        return pipe(prompt=prompt, generator=generator, **sampling)

    return generate
