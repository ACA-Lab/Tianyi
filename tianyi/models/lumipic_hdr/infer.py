"""Convert a source image to scene-linear HDR and save its tonemapped preview."""

from pathlib import Path

import inference_klein
from huggingface_hub import hf_hub_download, snapshot_download
from logc3 import LogC3
from PIL import Image

from tianyi.models.image_to_image import run_cli


def load_pipeline(config):
    base = snapshot_download(**config["base"])
    lora = Path(hf_hub_download(**config["lora"]))
    return inference_klein.load_pipeline(
        base, str(lora.parent), lora.name, cpu_offload=False
    )


def edit(pipe, request, sampling):
    if request["prompt"] != "Convert this image to HDR":
        raise ValueError("LumiPic requires the instruction 'Convert this image to HDR'")
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    hdr = inference_klein.convert_to_hdr(
        pipe, image, LogC3(), seed=request["seed"], **sampling
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    inference_klein.save_exr(hdr, str(output.with_suffix(".exr")))
    inference_klein.save_preview(hdr, str(output))


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
