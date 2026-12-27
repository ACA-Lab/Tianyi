"""Generate an LDraw brick structure from a text description."""

import argparse
import json
from pathlib import Path

from brickgpt.models import BrickGPT, BrickGPTConfig
from huggingface_hub import snapshot_download
from transformers import set_seed

from tianyi.models.modelscope_files import download_files

CONFIG = Path(__file__).with_name("config.json")


def load_model(*, device=None):
    config = json.loads(CONFIG.read_text())
    if device is not None:
        config["generation"]["device"] = device
    adapter = snapshot_download(**config["adapter"])
    base = download_files(**config["base"])
    return BrickGPT(
        BrickGPTConfig(
            model_name_or_path=adapter,
            base_model_name_or_path=str(base),
            **config["generation"],
        )
    )


def generate(model, prompt, seed, output, *, seed_device=None):
    set_seed(seed)
    if seed_device is not None:
        seed_device(seed)
    result = model(prompt)
    bricks = result["bricks"]
    output.mkdir(parents=True, exist_ok=True)
    (output / "generated.txt").write_text(bricks.to_txt())
    (output / "generated.ldr").write_text(bricks.to_ldr())
    return bricks


def main(*, load_model=load_model, generate=generate):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(load_model(), args.prompt, args.seed, args.output_dir)


if __name__ == "__main__":
    main()
