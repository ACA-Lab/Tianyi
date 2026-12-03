"""Generate an image with Stability AI's native SD3.5 Large Canny ControlNet."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from other_impls import SD3Tokenizer
from PIL import Image
from sd3_infer import SD3Inferencer

from tianyi.models.image_to_image import run_cli


def load_model(config):
    torch.set_num_threads(4)
    checkpoint = Path(snapshot_download(**config["base"]))
    controlnet = hf_hub_download(**config["controlnet"])
    tokenizer = SD3Tokenizer(checkpoint / "tokenizer", checkpoint / "tokenizer_3")

    model = SD3Inferencer()
    with TemporaryDirectory() as directory, torch.no_grad():
        encoders = Path(directory)
        for name, filename in config["encoders"].items():
            (encoders / name).symlink_to(checkpoint / "text_encoders" / filename)
        model.load(
            model=str(checkpoint / "sd3.5_large.safetensors"),
            shift=config["shift"],
            controlnet_ckpt=controlnet,
            model_folder=str(encoders),
            text_encoder_device="cpu",
            tokenizer=tokenizer,
        )
    return model


@torch.inference_mode()
def generate(model, request, sampling):
    size = (sampling["width"], sampling["height"])
    with Image.open(request["image"]) as source:
        pixels = np.asarray(
            source.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        )
    edges = Image.fromarray(cv2.Canny(pixels, 100, 200)).convert("RGB")

    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        condition = Path(directory) / "canny.png"
        edges.save(condition)
        model.gen_image(
            prompts=[request["prompt"]],
            seed=request["seed"],
            seed_type="fixed",
            out_dir=directory,
            controlnet_cond_image=str(condition),
            **sampling,
        )
        with Image.open(Path(directory) / "000000.png") as result:
            result.save(output)


if __name__ == "__main__":
    run_cli(load_model, generate, Path(__file__).with_name("config.json"), __doc__)
