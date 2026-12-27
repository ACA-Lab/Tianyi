"""Reduce reconstruction artifacts in rendered images with NVIDIA Fixer."""

from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from inference_pretrained_model import load_and_compile_model, process_single_image

from tianyi.models.image_to_image import run_cli


def download_checkpoint(config):
    return configure_checkpoint(Path(snapshot_download(**config["checkpoint"])))


def configure_checkpoint(root):
    from pix2pix_turbo_nocond_cosmos_base_faster_tokenizer import (
        config as cosmos_config,
    )

    cosmos_config.dit_path = str(root / "base/model_fast_tokenizer.pt")
    cosmos_config.tokenizer["vae_pth"] = str(root / "base/tokenizer_fast.pth")
    return root / "pretrained/pretrained_fixer.pkl"


def restore(checkpoint, request, sampling, *, device="cuda"):
    device = torch.device(device)
    dtype = torch.bfloat16
    # The archived runner seeds before loading the model for each image.
    torch.manual_seed(request["seed"])
    model = load_and_compile_model(
        str(checkpoint),
        timestep=sampling["timestep"],
        vae_skip_connection=False,
        batch_size=1,
        device=device,
        dtype=dtype,
        compile=False,
    ).eval()
    restore_image(model, request, sampling, device=device)


def restore_image(model, request, sampling, *, device):
    with torch.inference_mode():
        image, _ = process_single_image(
            model,
            str(request["image"]),
            resolution=sampling["width"],
            batch_size=1,
            h=sampling["height"],
            w=sampling["width"],
            dtype=torch.bfloat16,
            device=device,
        )
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    image.convert("RGB").save(output)


if __name__ == "__main__":
    run_cli(
        download_checkpoint,
        restore,
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
