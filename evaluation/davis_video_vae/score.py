"""Score unrounded video reconstructions before writing the H.264 previews."""

import argparse
import json
import math
from importlib import import_module
from pathlib import Path

import numpy as np
import torch

from evaluation.davis_video_vae.data import input_clips
from tianyi.models.video_vae import read_clip, save_clip


def main(*, model_package="tianyi.models"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    infer = import_module(f"{model_package}.{args.model}.infer")
    model = infer.load_model()
    ascend = model_package == "tianyi.platforms.Ascend_910B"
    backend = torch.npu if ascend else torch.cuda
    ffmpeg = "/opt/ffmpeg44/bin/ffmpeg" if ascend else "ffmpeg"
    scores = []
    with (args.output_dir / "clips.jsonl").open("w") as stream:
        for position, (name, path) in enumerate(input_clips(ffmpeg)):
            seed = 42 + position
            torch.manual_seed(seed)
            backend.manual_seed_all(seed)
            reference = read_clip(path, infer.SIZE)
            output = infer.reconstruct(model, reference)
            mse = float(np.mean((output - reference.astype(np.float32)) ** 2))
            psnr = 10 * math.log10(255**2 / mse) if mse else math.inf
            scores.append(psnr)
            save_clip(args.output_dir / (name + ".mp4"), output)
            stream.write(
                json.dumps(
                    {
                        "case": name,
                        "seed": seed,
                        "frames": len(reference),
                        "mse": mse,
                        "psnr_db": psnr,
                    }
                )
                + "\n"
            )
    result = {"clips": len(scores), "mean_psnr_db": sum(scores) / len(scores)}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
