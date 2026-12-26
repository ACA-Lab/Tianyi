"""Restore a degraded face portrait with Posterior-Mean Rectified Flow."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from lightning_models.mmse_rectified_flow import MMSERectifiedFlow
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

from tianyi.models.image_to_image import run_cli


def load_model(config, *, device="cuda"):
    checkpoint = config["checkpoint"]
    model_config = Path(hf_hub_download(**checkpoint, filename="config.json"))
    weights = hf_hub_download(**checkpoint, filename="model.safetensors")
    model = MMSERectifiedFlow(**json.loads(model_config.read_text()))
    model.load_state_dict(load_file(weights), strict=True)
    return model.to(device).eval()


def restore(model, request, sampling, *, device="cuda"):
    with Image.open(request["image"]) as image:
        condition = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
    torch.manual_seed(request["seed"])
    restored, _, _ = model.generate_reconstructions(
        condition, condition, None, sampling["num_flow_steps"], torch.device("cpu")
    )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(restored[0], output)


if __name__ == "__main__":
    run_cli(
        load_model,
        restore,
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
