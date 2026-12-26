"""Score RGB reconstruction PSNR on the archived Pexels subset."""

import argparse
import hashlib
import json
import math
from importlib import import_module
from pathlib import Path
from statistics import mean
from urllib.request import urlopen

import numpy as np
import torch

from tianyi.models.lightx2v_wan21_vae.infer import (
    CONFIG,
    read_frames,
    reconstruct,
)


def get_clip(row, directory):
    path = directory / row["name"]
    if (
        path.is_file()
        and hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    ):
        return path
    with urlopen(row["source_url"], timeout=60) as response:
        contents = response.read()
    if hashlib.sha256(contents).hexdigest() != row["sha256"]:
        raise ValueError(f"Pexels clip changed: {row['name']}")
    path.write_bytes(contents)
    return path


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["lightx2v_wan21_vae"])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    output = args.output_dir
    inputs = output / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    fixtures = json.loads(Path(__file__).with_name("fixtures.json").read_text())
    clips = [get_clip(row, inputs) for row in fixtures]
    config = json.loads(CONFIG.read_text())

    torch.set_num_threads(4)
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = infer.load_model(config)
    results = []
    for index, clip in enumerate(clips):
        frames = read_frames(clip, **config["input"])
        reconstruction = reconstruct(model, frames)
        mse = float(np.square(frames.astype(np.float32) - reconstruction).mean())
        psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
        filename = f"{index:02d}_frames.npz"
        np.savez_compressed(
            output / filename, input=frames, reconstruction=reconstruction
        )
        results.append(
            {"input": clip.name, "output": filename, "mse": mse, "psnr_db": psnr}
        )

    metrics = {
        "mean_psnr_db": mean(row["psnr_db"] for row in results),
        "results": results,
    }
    (output / "result.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["mean_psnr_db"])


if __name__ == "__main__":
    main()
