"""Edit a source image with LCM-LoRA for SSD-1B."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.models.lcm_img2img import edit, load_sdxl
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, device="cuda:0"):
    pipe = load_sdxl(download_files(**config["base"]))
    lora = config["lora"]
    pipe.load_lora_weights(
        lora["repo_id"], revision=lora["revision"], weight_name=lora["weight_name"]
    )
    pipe.fuse_lora()
    return pipe.to(device)


def main(device="cuda:0"):
    run_cli(
        partial(load_pipeline, device=device),
        partial(edit, size=1024, generator_device=device),
        Path(__file__).with_name("config.json"),
        __doc__,
    )


if __name__ == "__main__":
    main()
