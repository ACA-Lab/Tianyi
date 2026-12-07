"""Measure RGB PSNR on the 15 LOL v1 evaluation pairs."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from huggingface_hub import hf_hub_download
from PIL import Image

LOL_REPO = "keras-io/low-light-image-enhancement"
LOL_REVISION = "eb992d12eca55d932541b1c59f1e735718f41179"
EVAL = "lol_dataset/eval15"


def load_rgb(archive, filename):
    with archive.open(filename) as stream, Image.open(stream) as image:
        rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.float32)


def main(platform="models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model", choices=("keras_zero_dce", "keras_mirnet"), required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"tianyi.{platform}.{args.model}.infer")
    config_path = (
        Path(__file__).resolve().parents[2]
        / "tianyi"
        / "models"
        / args.model
        / "config.json"
    )
    model = infer.load_pipeline(json.loads(config_path.read_text()))
    dataset = hf_hub_download(LOL_REPO, "lol_dataset.zip", revision=LOL_REVISION)
    images = args.output_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    scores = {}
    with ZipFile(dataset) as archive:
        names = sorted(
            Path(name).name
            for name in archive.namelist()
            if name.startswith(f"{EVAL}/low/") and name.endswith(".png")
        )
        if len(names) != 15:
            raise ValueError(f"Expected 15 LOL pairs, found {len(names)}")
        for name in names:
            source = load_rgb(archive, f"{EVAL}/low/{name}")
            target = load_rgb(archive, f"{EVAL}/high/{name}") / 255.0
            result = np.asarray(infer.enhance(model, source))
            pixels = np.rint(np.clip(result, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(pixels).save(images / name)
            mse = float(np.mean((pixels.astype(np.float32) / 255.0 - target) ** 2))
            scores[name] = 10 * math.log10(1 / mse)
    summary = {"mean_psnr_db": sum(scores.values()) / len(scores), "images": scores}
    (args.output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
