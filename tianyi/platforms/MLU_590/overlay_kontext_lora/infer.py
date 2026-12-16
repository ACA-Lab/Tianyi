"""Edit one RGB image with Overlay Kontext on MLU590."""

import sys
from pathlib import Path

import torch
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.kontext_dev.model import apply_lora, fit_image, load_base
from tianyi.platforms.MLU_590.flux_lora_philox import generate
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    sys.modules["mistral_common"] = None
    prepare_runtime()
    import peft.tuners.lora.model as lora

    torch.set_num_threads(4)
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    pipe = load_base()
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    apply_lora(pipe, config["lora"])
    return pipe, config["prompt_prefix"]


def edit(model, request, sampling):
    pipe, prefix = model
    with Image.open(request["image"]) as source:
        size = sampling["width"], sampling["height"]
        image = fit_image(source.convert("RGB"), size)
    result = generate(
        pipe,
        f"{prefix} {request['prompt']}",
        image=image,
        seed=request["seed"],
        generator_device="mlu:0",
        **sampling,
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    config = (
        Path(__file__).resolve().parents[3] / "models/overlay_kontext_lora/config.json"
    )
    run_cli(load_pipeline, edit, config, __doc__)
