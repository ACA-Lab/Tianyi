"""Render and score the 25 frozen DTU views used for MVSplat on A100."""

import argparse
import json
import subprocess
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image
from skimage.metrics import structural_similarity

from tianyi.models.mvsplat.infer import render

RESOLUTION = (256, 256)
VIEW_COUNT = 49


def fetch_dataset(dataset_source, files, assets):
    missing = [name for name in files if not (assets / name).is_file()]
    if missing:
        archive = hf_hub_download(**dataset_source)
        assets.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "bsdtar",
                "-xf",
                archive,
                "-C",
                str(assets),
                "--strip-components",
                "2",
                *(f"mvs_training/dtu/{name}" for name in missing),
            ],
            check=True,
        )
    for name, digest in files.items():
        if sha256((assets / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"DTU fixture changed: {name}")


def camera_row(path):
    lines = path.read_text().splitlines()
    extrinsics = np.array([line.split() for line in lines[1:5]], dtype=np.float32)
    intrinsics = np.array([line.split() for line in lines[7:10]], dtype=np.float32)
    intrinsics[:2] *= 4
    extrinsics[:3, 3] /= 200
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    width, height = 2 * intrinsics[0, 2], 2 * intrinsics[1, 2]
    return [fx / width, fy / height, 0.5, 0.5, 0.0, 0.0, *extrinsics[:3].ravel()]


def encode_image(image):
    buffer = BytesIO()
    image.resize(RESOLUTION, Image.Resampling.BILINEAR).save(buffer, format="PNG")
    return torch.tensor(np.frombuffer(buffer.getvalue(), dtype=np.uint8).copy())


def create_chunk(cases, assets, root):
    placeholder = encode_image(Image.new("RGB", (640, 360)))
    examples = []
    for case in cases:
        cameras = [camera_row(assets / name) for name in case["cameras"]]
        camera_by_view = dict(zip(case["views"], cameras, strict=True))
        images = {}
        for view, name in zip(case["views"], case["images"], strict=True):
            with Image.open(assets / name) as image:
                images[view] = encode_image(image.convert("RGB"))
        examples.append(
            {
                "key": case["scene_key"],
                "url": "",
                "timestamps": torch.arange(VIEW_COUNT),
                "cameras": torch.tensor(
                    [camera_by_view.get(i, cameras[0]) for i in range(VIEW_COUNT)],
                    dtype=torch.float32,
                ),
                "images": [images.get(i, placeholder) for i in range(VIEW_COUNT)],
            }
        )
    test = root / "test"
    test.mkdir(parents=True, exist_ok=True)
    chunk = "000000.torch"
    torch.save(examples, test / chunk)
    index = {case["scene_key"]: chunk for case in cases}
    (test / "index.json").write_text(json.dumps(index) + "\n")


def rgb_array(path):
    with Image.open(path) as image:
        return (
            np.asarray(image.convert("RGB").resize(RESOLUTION), dtype=np.float32) / 255
        )


def score(cases, assets, predictions, output):
    results = []
    for case in sorted(cases, key=lambda row: row["scene_key"]):
        key = case["scene_key"]
        view = case["views"][0]
        prediction = rgb_array(predictions / key / "color" / f"{view:06d}.png")
        target = rgb_array(assets / case["images"][0])
        mse = np.mean((prediction - target) ** 2)
        psnr = float(-10 * np.log10(max(mse, np.float32(1e-12))))
        ssim = float(
            structural_similarity(
                prediction,
                target,
                channel_axis=2,
                data_range=1.0,
                gaussian_weights=True,
                win_size=11,
            )
        )
        results.append({"scene": key, "target": view, "psnr_db": psnr, "ssim": ssim})
    (output / "views.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in results)
    )
    return {
        "sample_count": len(results),
        "psnr_db": float(np.mean([row["psnr_db"] for row in results])),
        "ssim": float(np.mean([row["ssim"] for row in results])),
    }


def main(renderer=render):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--predictions", type=Path, help="Score an existing dtu/views2 directory"
    )
    args = parser.parse_args()

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    assets = output / "assets"
    cases = protocol["cases"]
    fetch_dataset(protocol["dataset"], protocol["files"], assets)
    predictions = args.predictions
    if predictions is None:
        dataset = output / "dataset"
        create_chunk(cases, assets, dataset)
        predictions = renderer(dataset, output / "predictions")

    metrics = json.dumps(score(cases, assets, predictions, output), indent=2)
    (output / "metrics.json").write_text(metrics + "\n")
    print(metrics)


if __name__ == "__main__":
    main()
