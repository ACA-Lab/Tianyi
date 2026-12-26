"""Evaluate GeoQuery on the 35 held-out Mip-NeRF 360 Kitchen views."""

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np
import torch
from depth_anything_3.api import DepthAnything3
from huggingface_hub import snapshot_download
from PIL import Image
from remotezip import RemoteZip
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

from tianyi.models.geoquery.infer import render

DATASET = "https://storage.googleapis.com/gresearch/refraw360/360_v2.zip"
MANIFEST = Path(__file__).with_name("kitchen.json")


def extract_scene(scene):
    manifest = json.loads(MANIFEST.read_text())
    with RemoteZip(DATASET, timeout=90) as archive:
        for name, digest in manifest["files"].items():
            target = scene / name
            data = archive.read(f"kitchen/{name}")
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Unexpected Kitchen dataset member: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    split = manifest["split"]
    (scene / "train_test_split_9.json").write_text(json.dumps(split))
    names = sorted((scene / "images_4").iterdir())
    return [names[index] for index in split["train_ids"]]


def prepare_scene(work, device="cuda"):
    if device == "mlu":
        import torch_mlu  # noqa: F401

    scene = work / "kitchen"
    images = extract_scene(scene)
    depth_weights = snapshot_download(
        "depth-anything/DA3METRIC-LARGE",
        revision="4010e39f3634a45bc60553321fb49fb760bd594e",
        allow_patterns=["config.json", "model.safetensors"],
    )
    model = DepthAnything3.from_pretrained(depth_weights).to(device=device).eval()
    prediction = model.inference(
        [str(image) for image in images],
        process_res=504,
        process_res_method="upper_bound_resize",
    )
    prepared = work / "kitchen_train_only"
    depth_root = work / "depth"
    canonical_depth = work / "canonical_depth.npy"
    np.save(canonical_depth, np.asarray(prediction.depth, dtype=np.float32))
    subprocess.run(
        [
            sys.executable if device == "mlu" else "/opt/geoquery-geometry/bin/python",
            str(Path(__file__).with_name("_geometry.py")),
            str(scene),
            str(canonical_depth),
            str(prepared),
            str(depth_root),
        ],
        env={**os.environ, "PYTHONPATH": "/opt/tianyi/geoquery/src"}
        if device == "cuda"
        else None,
        check=True,
    )
    return prepared, depth_root


def read_rgb(path):
    with Image.open(path) as image:
        rgb = np.array(image.convert("RGB"))
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 255


@torch.no_grad()
def score(output):
    torch.set_num_threads(4)
    metrics = {
        "psnr_db": PeakSignalNoiseRatio(data_range=1.0),
        "ssim": StructuralSimilarityIndexMeasure(data_range=1.0),
        "lpips_alex": LearnedPerceptualImagePatchSimilarity(
            net_type="alex", normalize=True
        ),
    }
    rendered = output / "renders"
    validation = rendered / "val" / "2999"
    fixed = rendered / "novel" / "2999" / "Fixed"
    rows = []
    for index in range(35):
        filename = f"{index:04d}.png"
        gt = read_rgb(validation / "GT" / filename)
        row = {"index": index}
        for kind, path in (
            ("refined", fixed / filename),
            ("raw", validation / "Pred" / filename),
        ):
            pred = read_rgb(path)
            if pred.shape != gt.shape or gt.shape[-2:] != (520, 779):
                raise ValueError(f"Unexpected image shape for {path}")
            for name, metric in metrics.items():
                row[f"{kind}_{name}"] = float(metric(pred, gt))
        rows.append(row)

    csv_path = output / "metrics_35.csv"
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {key: mean(row[key] for row in rows) for key in rows[0] if key != "index"}
    summary["n_views"] = len(rows)
    (output / "aggregate_metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("/outputs/geoquery"))
    parser.add_argument("--device", choices=("cuda", "mlu"), default="cuda")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="kitchen-", dir=args.output.resolve()) as directory:
        scene, depths = prepare_scene(Path(directory), args.device)
        render(scene, depths, args.output.resolve())
    score(args.output)


if __name__ == "__main__":
    main()
