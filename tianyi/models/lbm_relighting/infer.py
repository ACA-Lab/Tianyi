"""Relight a composite image with Jasper AI's Latent Bridge Matching model."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml
from huggingface_hub import hf_hub_download
from lbm.inference import evaluate, get_model
from PIL import Image

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def load_pipeline(config, *, device="cuda:0"):
    repo = config["checkpoint"]
    weights = hf_hub_download(**repo, filename="model.safetensors")
    settings = Path(hf_hub_download(**repo, filename="config.yaml"))
    author_config = yaml.safe_load(settings.read_text())
    author_config["backbone_signature"] = str(download_files(**config["backbone"]))

    with TemporaryDirectory(prefix="lbm-") as directory:
        model_dir = Path(directory)
        (model_dir / "model.safetensors").symlink_to(Path(weights).resolve())
        (model_dir / "config.yaml").write_text(yaml.safe_dump(author_config))
        return get_model(str(model_dir), torch_dtype=torch.bfloat16, device=device)


@torch.inference_mode()
def relight(model, request, sampling, *, seed_device=None):
    with Image.open(request["image"]) as source:
        image = source.convert("RGB")
    seed = request["seed"]
    torch.manual_seed(seed)
    if seed_device is not None:
        seed_device(seed)
    result = evaluate(model, image, **sampling)
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    result.save(output)


if __name__ == "__main__":
    run_cli(
        load_pipeline,
        relight,
        Path(__file__).with_name("config.json"),
        __doc__,
        prompt_required=False,
    )
