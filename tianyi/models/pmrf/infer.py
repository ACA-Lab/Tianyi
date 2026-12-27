"""Restore a degraded face portrait with Posterior-Mean Rectified Flow."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

from tianyi.models.image_to_image import run_cli


def load_checkpoint(config):
    checkpoint = config["checkpoint"]
    model_config = Path(hf_hub_download(**checkpoint, filename="config.json"))
    weights = hf_hub_download(**checkpoint, filename="model.safetensors")
    return json.loads(model_config.read_text()), load_file(weights)


def load_model(config, *, device="cuda"):
    from lightning_models.mmse_rectified_flow import MMSERectifiedFlow

    params, weights = load_checkpoint(config)
    model = MMSERectifiedFlow(**params)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


def restore_image(reconstruct, request, sampling, *, device):
    with Image.open(request["image"]) as image:
        condition = to_tensor(image.convert("RGB")).unsqueeze(0).to(device)
    torch.manual_seed(request["seed"])
    restored = reconstruct(condition, sampling["num_flow_steps"])
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    save_image(restored[0], output)


def restore(model, request, sampling, *, device="cuda"):
    def reconstruct(condition, steps):
        restored, _, _ = model.generate_reconstructions(
            condition, condition, None, steps, torch.device("cpu")
        )
        return restored

    restore_image(reconstruct, request, sampling, device=device)


if __name__ == "__main__":
    run_cli(
        load_model,
        restore,
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
