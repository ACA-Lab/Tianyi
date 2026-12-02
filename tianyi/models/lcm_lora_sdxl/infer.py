"""Edit a source image with LCM-LoRA for SDXL."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.lcm_img2img import edit, load_sdxl


def load_pipeline(config):
    base = config["base"]
    pipe = load_sdxl(base["repo_id"], revision=base["revision"]).to("cuda:0")
    lora = config["lora"]
    pipe.load_lora_weights(
        lora["repo_id"], revision=lora["revision"], weight_name=lora["weight_name"]
    )
    pipe.fuse_lora()
    return pipe


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        partial(edit, size=1024),
        Path(__file__).with_name("config.json"),
        __doc__,
    )
