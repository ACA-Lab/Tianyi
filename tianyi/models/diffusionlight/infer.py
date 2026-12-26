"""Paint a chrome light probe using DiffusionLight's iterative inpainting."""

import json
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import inpaint
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image
from relighting import argument, inpainter

from tianyi.models.image_to_image import run_cli
from tianyi.models.modelscope_files import download_files


def download_checkpoints(config, *, local_files_only=False):
    bases = json.loads((Path(__file__).parents[1] / "lora_bases.json").read_text())
    argument.SD_MODELS["sdxl"] = str(
        download_files(**bases[config["base"]]["checkpoint"])
    )
    argument.CONTROLNET_MODELS["sdxl"] = snapshot_download(
        **config["controlnet"], local_files_only=local_files_only
    )
    argument.VAE_MODELS["sdxl"] = snapshot_download(
        **config["vae"], local_files_only=local_files_only
    )
    inpainter.DEPTH_ESTIMATOR = snapshot_download(
        **config["depth"], local_files_only=local_files_only
    )
    return hf_hub_download(**config["lora"], local_files_only=local_files_only)


def generate(lora_path, request, sampling):
    output = Path(request["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="diffusionlight-", dir=output.parent) as directory:
        folder = Path(directory)
        inputs = folder / "input"
        inputs.mkdir()
        with Image.open(request["image"]) as source:
            source.convert("RGB").save(inputs / "source.png")
        args = {
            **sampling,
            "dataset": inputs,
            "output_dir": folder,
            "cache_dir": folder / "cache",
            "prompt": request["prompt"],
            "seed": request["seed"],
            "lora_path": lora_path,
            "limit_input": 1,
        }
        command = [inpaint.__file__, "--no_random_loader"]
        for name, value in args.items():
            command.extend((f"--{name}", str(value)))
        argv = sys.argv
        sys.argv = command
        try:
            inpaint.main()
        finally:
            sys.argv = argv
        raw = folder / "raw" / f"source_ev-00_seed{request['seed']}.png"
        shutil.copyfile(raw, output)


if __name__ == "__main__":
    run_cli(
        download_checkpoints, generate, Path(__file__).with_name("config.json"), __doc__
    )
