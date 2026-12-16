"""Restore an RGB image from a natural-language instruction with InstructIR."""

from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download, snapshot_download
from models.instructir import create_model
from PIL import Image
from text.models import LanguageModel, LMHead

from tianyi.models.image_to_image import run_cli


def load_pipeline(config, *, device="cuda:0"):
    image_model = create_model(**config["image_model"])
    head = LMHead(**config["language_head"])
    for module, name in (
        (image_model, "im_instructir-7d.pt"),
        (head, "lm_instructir-7d.pt"),
    ):
        weights = hf_hub_download(config["repo_id"], name, revision=config["revision"])
        module.load_state_dict(
            torch.load(weights, map_location="cpu", weights_only=True)
        )
        module.eval().to(device)
    encoder = LanguageModel(model=snapshot_download(**config["text_encoder"]))
    # Upstream selects normalized mean pooling from the model's repository name.
    encoder.model_name = config["text_encoder"]["repo_id"]
    return image_model, encoder.eval(), head


@torch.inference_mode()
def edit(model, request, sampling):
    image_model, encoder, head = model
    device = next(image_model.parameters()).device
    torch.manual_seed(request["seed"])
    torch.get_device_module(device).manual_seed_all(request["seed"])
    with Image.open(request["image"]) as source:
        rgb = np.asarray(source.convert("RGB"), dtype=np.float32) / 255.0
    pixels = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)
    embedding, _ = head(encoder(request["prompt"]).to(device))
    restored = image_model(pixels, embedding)[0].clamp(0, 1).permute(1, 2, 0)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((restored.cpu().numpy() * 255).round().astype(np.uint8)).save(
        output
    )


if __name__ == "__main__":
    run_cli(load_pipeline, edit, Path(__file__).with_name("config.json"), __doc__)
