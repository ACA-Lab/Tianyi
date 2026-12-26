"""Report whole-frame and subtitle-region PSNR and SSIM over 15 paired clips."""

import argparse
import json
import subprocess
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import conv2d

from evaluation.davis_subtitle_removal.data import clips


def decode(path):
    raw = subprocess.check_output(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-i",
            path,
            "-vsync",
            "0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ]
    )
    return np.frombuffer(raw, dtype=np.uint8).reshape(49, 480, 720, 3)


def frame_scores(predictions, targets, roi=None):
    x = torch.from_numpy(predictions.astype(np.float32) / 255).permute(0, 3, 1, 2)
    y = torch.from_numpy(targets.astype(np.float32) / 255).permute(0, 3, 1, 2)
    if roi:
        left, top, right, bottom = roi
        x, y = x[:, :, top:bottom, left:right], y[:, :, top:bottom, left:right]
    mse = (x - y).square().mean((1, 2, 3)).clamp_min(1e-12)
    offsets = np.arange(11, dtype=np.float32) - 5
    gaussian = np.exp(-(offsets**2) / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    kernel = (
        torch.from_numpy(np.outer(gaussian, gaussian))
        .view(1, 1, 11, 11)
        .expand(3, 1, 11, 11)
    )
    mx, my = conv2d(x, kernel, groups=3), conv2d(y, kernel, groups=3)
    vx = conv2d(x * x, kernel, groups=3) - mx.square()
    vy = conv2d(y * y, kernel, groups=3) - my.square()
    cov = conv2d(x * y, kernel, groups=3) - mx * my
    ssim = ((2 * mx * my + 0.01**2) * (2 * cov + 0.03**2)) / (
        (mx.square() + my.square() + 0.01**2) * (vx + vy + 0.03**2)
    )
    return (-10 * torch.log10(mse)).numpy(), ssim.mean((1, 2, 3)).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path)
    parser.add_argument("--platform", choices=["a100", "mlu590"], default="a100")
    args = parser.parse_args()
    torch.set_num_threads(4)
    models = (
        "tianyi.platforms.MLU_590" if args.platform == "mlu590" else "tianyi.models"
    )
    infer = import_module(f"{models}.{args.model}.infer")
    model = infer.load_model()
    per_clip = []
    with (args.output_dir / "frames.jsonl").open("w") as log:
        for index, (sequence, path, targets, roi) in enumerate(
            clips(args.output_dir, input_dir=args.input_dir)
        ):
            raw = infer.remove_subtitles(model, path, 42 + index)
            output = args.output_dir / f"{sequence}.mp4"
            infer.save_output(raw, output)
            summary = {}
            for variant, frames in (
                ("input", decode(path)),
                ("decoder", raw),
                ("output", decode(output)),
            ):
                for region, bounds in (("whole", None), ("subtitle", roi)):
                    # Score a few frames at a time to keep CPU convolution buffers bounded.
                    batches = [
                        frame_scores(frames[i : i + 4], targets[i : i + 4], bounds)
                        for i in range(0, len(targets), 4)
                    ]
                    psnr, ssim = (np.concatenate(parts) for parts in zip(*batches))
                    prefix = f"{variant}_{region}"
                    summary[f"{prefix}_psnr_db"] = float(psnr.mean())
                    summary[f"{prefix}_ssim"] = float(ssim.mean())
                    for frame, (db, similarity) in enumerate(zip(psnr, ssim)):
                        log.write(
                            json.dumps(
                                {
                                    "sequence": sequence,
                                    "frame": frame,
                                    "variant": variant,
                                    "region": region,
                                    "psnr_db": float(db),
                                    "ssim": float(similarity),
                                }
                            )
                            + "\n"
                        )
            per_clip.append(summary)
    scores = {
        key: float(np.mean([row[key] for row in per_clip])) for key in per_clip[0]
    }
    result = {"clips": len(per_clip), "frames": 49 * len(per_clip), **scores}
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
