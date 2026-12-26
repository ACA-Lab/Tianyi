"""Edit a source image with VIBE's native Sana and Qwen3-VL pipeline."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from vibe.editor import ImageEditor

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    torch.set_num_threads(4)
    return ImageEditor(
        checkpoint_path=snapshot_download(**config["snapshot"]), device=device
    )


def edit(editor, request, sampling):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    result = editor.generate_edited_image(
        request["prompt"],
        conditioning_image=image,
        seed=request["seed"],
        num_images_per_prompt=1,
        **sampling,
    )[0]
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
