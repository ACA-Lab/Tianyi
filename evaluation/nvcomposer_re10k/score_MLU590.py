"""Compare fourteen novel views with three held-out frames from one scene."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import av
import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from torchvision.models import inception_v3


def kid(reference, generated):
    dimensions = reference.shape[1]
    xx = (reference @ reference.T / dimensions + 1) ** 3
    yy = (generated @ generated.T / dimensions + 1) ** 3
    xy = (reference @ generated.T / dimensions + 1) ** 3
    n, m = len(reference), len(generated)
    return float(
        (xx.sum() - np.trace(xx)) / (n * (n - 1))
        + (yy.sum() - np.trace(yy)) / (m * (m - 1))
        - 2 * xy.mean()
    )


def prepare_frames(shard, directory, protocol):
    dataset = torch.load(shard, map_location="cpu", weights_only=True)
    scene = next(row for row in dataset if row["key"] == protocol["scene"])
    for index, digest in protocol["frame_sha256"].items():
        data = scene["images"][int(index)].numpy().tobytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected RealEstate10K frame {index}")
        (directory / f"{index}.jpg").write_bytes(data)


@torch.inference_mode()
def features(model, images):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    batch = []
    for image in images:
        pixels = torch.from_numpy(np.array(image.convert("RGB")))
        pixels = pixels.permute(2, 0, 1).float().unsqueeze(0) / 255
        resized = torch.nn.functional.interpolate(
            pixels, (299, 299), mode="bilinear", align_corners=False
        )
        batch.append(((resized - mean) / std).squeeze(0))
    return np.concatenate(
        [
            model(torch.stack(batch[i : i + 8])).float().cpu().numpy()
            for i in range(0, len(batch), 8)
        ]
    )


def score(video, references, frame_count):
    with av.open(str(video)) as container:
        frames = [frame.to_image() for frame in container.decode(video=0)]
    if len(frames) != frame_count:
        raise ValueError(f"Expected {frame_count} decoded frames, found {len(frames)}")
    weights = torch.hub.load_state_dict_from_url(
        "https://download.pytorch.org/models/inception_v3_google-1a9a5a14.pth",
        map_location="cpu",
        check_hash=True,
        weights_only=True,
    )
    model = inception_v3(weights=None, init_weights=False, transform_input=False)
    model.load_state_dict(weights)
    model.fc = torch.nn.Identity()
    model.eval()
    targets = []
    for path in references:
        with Image.open(path) as image:
            targets.append(image.convert("RGB"))
    return kid(features(model, targets), features(model, frames))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    directory = Path("/outputs")
    inputs = directory / "inputs"
    inputs.mkdir(parents=True, exist_ok=True)
    prepare_frames(hf_hub_download(**protocol["dataset"]), inputs, protocol)
    video = directory / "generated.mp4"
    if not args.score_only:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "tianyi.platforms.MLU_590.nvcomposer.infer",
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
    value = score(video, references, protocol["generated_frames"])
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
