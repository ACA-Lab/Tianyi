"""Stylize a reference image with OmniConsistency and its oil-painting LoRA."""

import json
from pathlib import Path

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda"):
    import torch
    from huggingface_hub import hf_hub_download
    from src_inference import lora_helper
    from src_inference.pipeline import FluxPipeline

    from tianyi.models.modelscope_files import download_files

    torch.set_num_threads(4)
    bases = json.loads(
        (Path(__file__).resolve().parent.parent / "lora_bases.json").read_text()
    )
    base = download_files(**bases["flux_1_dev"]["checkpoint"])
    conditioning = hf_hub_download(
        **config["weights"], filename=config["conditioning_adapter"]
    )
    style = Path(hf_hub_download(**config["weights"], filename=config["style_adapter"]))

    pipe = FluxPipeline.from_pretrained(
        base, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    lora_helper.device = device
    lora_helper.set_single_lora(
        pipe.transformer,
        conditioning,
        lora_weights=[1],
        cond_size=config["sampling"]["cond_size"],
    )
    pipe.unload_lora_weights()
    pipe.load_lora_weights(str(style.parent), weight_name=style.name)
    return pipe


def generate(pipe, request, sampling):
    import torch
    from PIL import Image

    with Image.open(request["image"]) as source:
        reference = source.convert("RGB")
    with torch.inference_mode():
        image = pipe(
            request["prompt"],
            spatial_images=[reference],
            subject_images=[],
            generator=torch.Generator("cpu").manual_seed(request["seed"]),
            **sampling,
        ).images[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, generate, Path(__file__).with_name("config.json"), __doc__)
