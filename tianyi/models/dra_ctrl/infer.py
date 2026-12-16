"""Run the DRA-Ctrl style-transfer pipeline."""

import json
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.image_to_image import read_requests


def initialize(base):
    from gradio_app_hf import init_basemodel

    init_basemodel(
        "VerylowRAM_LowVRAM",
        i2v_model_root=base,
        quantizeTransformer=False,
        extraModelsToQuantize=[],
    )


def run(load_model):
    requests = read_requests(__doc__, source_description_required=True)

    from gradio_app_hf import process_image_and_text

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    base = snapshot_download(**config["base"])
    lora = hf_hub_download(**config["lora"])
    load_model(base)
    for request in requests:
        with Image.open(request["image"]) as source:
            image = source.convert("RGB")
        result, _ = process_image_and_text(
            image,
            request["prompt"],
            request["source_description"],
            task="style_transfer",
            random_seed=request["seed"],
            num_steps=config["num_steps"],
            inpainting=False,
            fill_x1=128,
            fill_x2=384,
            fill_y1=128,
            fill_y2=384,
            lora_path=lora,
            export_video=False,
        )
        output = Path(request["output"])
        output.parent.mkdir(parents=True, exist_ok=True)
        result.save(output)


if __name__ == "__main__":
    run(initialize)
