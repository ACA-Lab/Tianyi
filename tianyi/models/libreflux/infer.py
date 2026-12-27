"""Generate images with the publisher's LibreFLUX pipeline."""

from pathlib import Path

import torch
from diffusers import DiffusionPipeline
from huggingface_hub import snapshot_download

from tianyi.models.text_to_image import run_cli


def load_pipeline(config, *, device=None):
    source = snapshot_download(**config["checkpoint"])
    pipe = DiffusionPipeline.from_pretrained(
        source,
        custom_pipeline=source,
        torch_dtype=torch.bfloat16,
        use_safetensors=True,
        trust_remote_code=True,
        local_files_only=True,
    )
    if device is None:
        pipe.enable_model_cpu_offload(gpu_id=0)
    else:
        pipe.to(device)
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    generator = torch.Generator("cpu").manual_seed(seed)
    with torch.inference_mode():
        (images,) = pipe(
            prompt=prompt, generator=generator, return_dict=False, **sampling
        )
    return images[0]


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
