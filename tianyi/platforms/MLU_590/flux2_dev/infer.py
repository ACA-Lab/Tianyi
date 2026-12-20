"""Edit an RGB image with FLUX.2 [dev] on MLU590."""

import sys
from pathlib import Path

from tianyi.models.image_to_image import run_cli

CONFIG = Path(__file__).resolve().parents[3] / "models/flux2_dev/config.json"


def load_pipeline(config):
    import torch
    import torch_mlu  # noqa: F401
    from diffusers import Flux2Pipeline
    from transformers import AutoTokenizer, PixtralImageProcessorFast, PixtralProcessor

    from tianyi.platforms.MLU_590.flux2_klein import use_cpu_positions

    torch.set_num_threads(4)
    use_cpu_positions()
    repo, revision = config["repo_id"], config["revision"]
    tokenizer = AutoTokenizer.from_pretrained(
        repo, subfolder="tokenizer", revision=revision
    )
    # The ImgEdit run used a trailing newline after the last Jinja block.
    tokenizer.chat_template += "\n"
    processor = PixtralProcessor(
        image_processor=PixtralImageProcessorFast(**config["image_processor"]),
        tokenizer=tokenizer,
        chat_template=tokenizer.chat_template,
        **config["pixtral"],
    )
    pipe = Flux2Pipeline.from_pretrained(
        repo, revision=revision, tokenizer=processor, torch_dtype=torch.bfloat16
    )
    pipe.enable_model_cpu_offload(device="mlu:0")
    return pipe


def edit(pipe, request, sampling):
    from PIL import Image

    from tianyi.models.diffusers_img2img import sample_image

    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    sample_image(pipe, request, sampling, image, generator_device="mlu:0")


if __name__ == "__main__":
    for module in ("deepspeed", "transformer_engine", "xformers"):
        sys.modules[module] = None
    run_cli(load_pipeline, edit, CONFIG, __doc__)
