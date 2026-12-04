"""Edit an image with Krea 2 Turbo and the depth-control LoRA."""

import importlib
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import torch
from accelerate import cpu_offload
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

from tianyi.models.image_to_image import run_cli

ROOT = Path(__file__).resolve().parent


def load_pipeline(config):
    with TemporaryDirectory(prefix="krea-depth-") as folder:
        for name in ("pipeline.py", "mmdit.py"):
            urlretrieve(f"{config['source']}/{name}", Path(folder) / name)
        subprocess.run(
            ["patch", "--fuzz=0", "-p1", "-i", ROOT / "a100.patch"],
            cwd=folder,
            check=True,
        )
        sys.path.insert(0, folder)
        try:
            pipeline = importlib.import_module("pipeline")
        finally:
            sys.path.pop(0)

    torch.backends.cuda.enable_cudnn_sdp(False)
    pipe = pipeline.DepthLoRAPipeline(
        hf_hub_download(**config["checkpoint"]),
        hf_hub_download(**config["adapter"]),
        encoder=snapshot_download(**config["encoder"]),
        vae=snapshot_download(**config["vae"]),
        depth=snapshot_download(**config["depth"]),
    )
    cpu_offload(pipe.text.qwen, execution_device=torch.device("cuda:0"))
    return pipe


def edit(pipe, request, sampling):
    with Image.open(request["image"]) as source:
        generated, _ = pipe(
            source.convert("RGB"),
            prompt=request["prompt"] or "",
            seed=request["seed"],
            **sampling,
        )
    target = Path(request["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    generated.save(target)


if __name__ == "__main__":
    run_cli(load_pipeline, edit, ROOT / "config.json", __doc__, prompt_required=False)
