"""Generate and score the frozen RealEstate10K NVComposer diagnostic clip."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image

from evaluation.inception_kid import kid, load_model


def prepare_frames(shard, directory, protocol):
    dataset = torch.load(shard, map_location="cpu", weights_only=True)
    scene = next(row for row in dataset if row["key"] == protocol["scene"])
    for index, digest in protocol["frame_sha256"].items():
        data = scene["images"][int(index)].numpy().tobytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected RealEstate10K frame {index}")
        (directory / f"{index}.jpg").write_bytes(data)


@torch.inference_mode()
def features(model, paths):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    device = next(model.parameters()).device
    images = []
    for path in paths:
        with Image.open(path) as image:
            pixels = torch.from_numpy(np.array(image.convert("RGB")))
        pixels = pixels.permute(2, 0, 1).float().unsqueeze(0) / 255
        resized = torch.nn.functional.interpolate(
            pixels, (299, 299), mode="bilinear", align_corners=False
        )
        images.append(((resized - mean) / std).squeeze(0))
    return np.concatenate(
        [
            model(torch.stack(images[i : i + 8]).to(device)).float().cpu().numpy()
            for i in range(0, len(images), 8)
        ]
    )


def score(video, references, frame_count, *, device="cuda", ffmpeg="ffmpeg"):
    with TemporaryDirectory(dir=video.parent) as temporary:
        directory = Path(temporary)
        subprocess.run(
            [
                ffmpeg,
                "-v",
                "error",
                "-i",
                video,
                "-vsync",
                "0",
                directory / "frame-%02d.png",
            ],
            check=True,
        )
        frames = sorted(directory.glob("frame-*.png"))
        if len(frames) != frame_count:
            raise ValueError(
                f"Expected {frame_count} decoded frames, found {len(frames)}"
            )
        model = load_model(device)
        return kid(features(model, references), features(model, frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/nvcomposer"))
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--platform", choices=("a100", "ascend910b"), default="a100")
    args = parser.parse_args()
    inference = "tianyi.models.nvcomposer.infer"
    device, ffmpeg = "cuda", "ffmpeg"
    if args.platform == "ascend910b":
        from imageio_ffmpeg import get_ffmpeg_exe

        inference = "tianyi.platforms.Ascend_910B.nvcomposer.infer"
        device, ffmpeg = "cpu", get_ffmpeg_exe()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    directory = args.output_dir
    inputs = directory / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    prepare_frames(hf_hub_download(**protocol["dataset"]), inputs, protocol)
    video = directory / "generated.mp4"
    if not args.score_only:
        subprocess.run(
            [
                sys.executable,
                "-m",
                inference,
                "--images",
                *(inputs / f"{index}.jpg" for index in protocol["context_indices"]),
                "--output",
                video,
                "--seed",
                str(protocol["seed"]),
                "--steps",
                str(protocol["steps"]),
                "--angle-x",
                str(protocol["angle_x"]),
                "--angle-y",
                str(protocol["angle_y"]),
                "--radius",
                str(protocol["radius"]),
            ],
            check=True,
        )
    references = [inputs / f"{index}.jpg" for index in protocol["reference_indices"]]
    value = score(
        video, references, protocol["generated_frames"], device=device, ffmpeg=ffmpeg
    )
    metrics = {
        "metric": "Single-scene unpaired polynomial KID",
        "value": value,
        "target_count": len(references),
        "generated_count": protocol["generated_frames"],
    }
    (directory / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
