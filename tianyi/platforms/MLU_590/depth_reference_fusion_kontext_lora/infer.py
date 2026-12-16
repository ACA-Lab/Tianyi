"""Edit one RGB image with Depth Reference Fusion on MLU590."""

from pathlib import Path

import torch
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.MLU_590.flux_lora_philox import generate
from tianyi.platforms.MLU_590.sd15_diffusers import prepare_runtime


def load_pipeline(config):
    prepare_runtime()
    import peft.tuners.lora.model as lora

    from tianyi.models.kontext_dev.model import apply_lora, load_base

    torch.set_num_threads(4)
    lora.is_bnb_available = lora.is_bnb_4bit_available = lambda: False
    pipe = load_base()
    apply_lora(pipe, config["lora"])
    pipe.enable_model_cpu_offload(gpu_id=0, device="mlu")
    pipe.vae.enable_tiling()
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    result = generate(
        pipe,
        request["prompt"],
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
        Path(__file__).resolve().parents[3]
        / "models/depth_reference_fusion_kontext_lora/config.json"
    )
    run_cli(load_pipeline, edit, config, __doc__)
