"""Generate images with the XLabs anime LoRA and the native FLUX.1-dev sampler."""

from pathlib import Path

from huggingface_hub import hf_hub_download

from tianyi.models.text_to_image import run_cli
from tianyi.models.xlabs_controlnet.model import load_base


def load_pipeline(config, *, device="cuda"):
    pipe = load_base(device=device)
    pipe.set_lora(
        local_path=hf_hub_download(**config["lora"]),
        lora_weight=config["lora_weight"],
    )
    return pipe


def generate(pipe, prompt, *, seed, **sampling):
    return pipe(f"{prompt}, anime", seed=seed, **sampling)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
