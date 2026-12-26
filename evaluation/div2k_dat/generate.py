"""Reconstruct the center crop of each DIV2K validation photograph at 4×."""

import argparse
from importlib import import_module
from pathlib import Path

from PIL import Image

from evaluation.div2k_sr.score import archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument(
        "--platform", choices=("a100", "muxic500", "ascend910b"), default="a100"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    args = parser.parse_args()
    reference = args.output_dir / "reference"
    output = args.output_dir / "reconstructions"
    reference.mkdir(exist_ok=True)
    output.mkdir(exist_ok=True)
    models = {
        "a100": "tianyi.models",
        "muxic500": "tianyi.platforms.MUXI_C500",
        "ascend910b": "tianyi.platforms.Ascend_910B",
    }
    infer = import_module(f"{models[args.platform]}.{args.model}.infer")
    model = infer.load_model()
    with archive("DIV2K_valid_HR.zip") as source:
        for i in range(801, 901):
            name = f"{i:04d}.png"
            with (
                source.open("DIV2K_valid_HR/" + name) as member,
                Image.open(member) as image,
            ):
                left, top = (image.width - 256) // 2, (image.height - 256) // 2
                target = image.convert("RGB").crop((left, top, left + 256, top + 256))
            low = target.resize((64, 64), Image.Resampling.BICUBIC)
            target.save(reference / name)
            infer.upscale(model, low).save(output / name)


if __name__ == "__main__":
    main()
