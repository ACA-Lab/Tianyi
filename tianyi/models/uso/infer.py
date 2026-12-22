"""Generate images using the USO subject adapter and its published reference."""

import hashlib
import os
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import SiglipVisionModel

from tianyi.models.text_to_image import run_cli
from tianyi.models.uno_uso import set_checkpoint_paths


def load_pipeline(config, *, device="cuda:0"):
    adapter = Path(snapshot_download(**config["adapter"])) / "uso_flux_v1.0"
    encoder_path = snapshot_download(**config["image_encoder"])
    set_checkpoint_paths(adapter / "dit_lora.safetensors")
    os.environ["PROJECTION_MODEL"] = str(adapter / "projector.safetensors")
    os.environ["SIGLIP_PATH"] = encoder_path
    from uso.flux.pipeline import USOPipeline, preprocess_ref

    reference = config["reference"]
    with urlopen(reference["url"]) as response:
        content = response.read()
    if hashlib.sha256(content).hexdigest() != reference["sha256"]:
        raise ValueError("Unexpected content for the pinned USO reference")
    with Image.open(BytesIO(content)) as image:
        ref = preprocess_ref(image.convert("RGB"), 512)

    device = torch.device(device)
    vision = (
        SiglipVisionModel.from_pretrained(encoder_path, local_files_only=True)
        .eval()
        .to(device)
    )
    pipeline = USOPipeline(
        "flux-dev",
        device,
        offload=True,
        only_lora=True,
        lora_rank=128,
        hf_download=False,
    )
    pipeline.model.vision_encoder = vision
    return pipeline, ref


@torch.inference_mode()
def generate(pipeline, prompt, *, seed, **sampling):
    model, reference = pipeline
    return model(
        prompt=prompt, seed=seed, ref_imgs=[reference], siglip_inputs=[], **sampling
    )


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        Path(__file__).with_name("config.json"),
        __doc__,
        generate=generate,
    )
