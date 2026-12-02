"""Prepare the frozen RMBG-2.0 background masks on the CPU."""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file
from torchvision import transforms
from transformers.dynamic_module_utils import get_class_from_dynamic_module

from tianyi.models.image_to_image import run_cli


def mask_path(request):
    output = Path(request["output"])
    return output.parent / "rmbg2-background" / (output.name + ".png")


def load_predictor(config):
    torch.set_num_threads(8)
    repo = config["repo_id"]
    revision = config["revision"]
    model_class = get_class_from_dynamic_module(
        "birefnet.BiRefNet", repo, revision=revision, code_revision=revision
    )
    model = model_class()
    weights = hf_hub_download(repo, "model.safetensors", revision=revision)
    model.load_state_dict(load_file(weights))
    transform = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )
    expected = json.loads(Path(__file__).with_name("imgedit50.json").read_text())
    return model.eval(), transform, expected


@torch.inference_mode()
def prepare(predictor, request, sampling):
    model, transform, expected = predictor
    source = Path(request["image"])
    with Image.open(source) as original:
        image = original.convert("RGB")
    outputs = model(transform(image).unsqueeze(0))
    foreground = F.interpolate(
        outputs[-1].sigmoid(),
        size=(image.height, image.width),
        mode="bilinear",
        align_corners=False,
    )[0, 0]
    pixels = (foreground < 0.5).to(torch.uint8).mul(255).numpy()
    source_key = hashlib.sha256(source.read_bytes()).hexdigest()
    if (
        source_key in expected
        and hashlib.sha256(pixels.tobytes()).hexdigest() != expected[source_key]
    ):
        raise ValueError(
            f"Background mask differs from the frozen ImgEdit50 mask for {source.name}"
        )
    path = mask_path(request)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


if __name__ == "__main__":
    run_cli(load_predictor, prepare, Path(__file__).with_name("config.json"), __doc__)
