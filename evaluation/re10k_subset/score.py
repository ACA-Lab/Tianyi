"""Render and score the indexed target views in the author's RealEstate10K subset."""

import argparse
import json
import math
import shutil
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import gdown
import numpy as np
import torch
from PIL import Image
from skimage.metrics import structural_similarity

from tianyi.models.pixelsplat.infer import AUTHOR_INDEX, render


def prepare(dataset):
    source = gdown.cached_download(
        "https://drive.google.com/uc?id=1E1ui59ffUxXiDauDlrSCRKvB6qyQec7D",
        hash="sha256:fe08f7aad99d0fe9c171aa585816bb5f372a5e8804ac330a6dfb01e98fec8809",
    )
    test = dataset / "test"
    test.mkdir(parents=True, exist_ok=True)
    with ZipFile(source) as archive:
        for name in ("index.json", "000000.torch", "000001.torch", "000002.torch"):
            with (
                archive.open(f"re10k_subset/test/{name}") as src,
                (test / name).open("wb") as dst,
            ):
                shutil.copyfileobj(src, dst)


def score(dataset, predictions, view_index, output):
    views = json.loads(view_index.read_text())
    scores = []
    scenes = 0
    with (output / "views.jsonl").open("w") as rows:
        for chunk in sorted((dataset / "test").glob("*.torch")):
            for example in torch.load(chunk, map_location="cpu", weights_only=True):
                scene = example["key"]
                targets = views[scene]
                if targets is None:
                    continue
                scenes += 1
                for index in targets["target"]:
                    source = BytesIO(example["images"][index].numpy().tobytes())
                    name = f"{index:06d}.png"
                    with (
                        Image.open(source) as image,
                        Image.open(predictions / scene / "color" / name) as result,
                    ):
                        target = (
                            np.asarray(
                                image.convert("RGB").resize(result.size),
                                dtype=np.float32,
                            )
                            / 255
                        )
                        predicted = (
                            np.asarray(result.convert("RGB"), dtype=np.float32) / 255
                        )
                    mse = float(np.mean((predicted - target) ** 2))
                    psnr = -10 * math.log10(max(mse, 1e-12))
                    ssim = float(
                        structural_similarity(
                            predicted,
                            target,
                            channel_axis=2,
                            gaussian_weights=True,
                            win_size=11,
                            data_range=1.0,
                        )
                    )
                    scores.append((psnr, ssim))
                    rows.write(
                        json.dumps(
                            {
                                "scene": scene,
                                "view": index,
                                "psnr_db": psnr,
                                "ssim": ssim,
                            }
                        )
                        + "\n"
                    )
    metrics = {
        "scenes": scenes,
        "target_views": len(scores),
        "psnr_db": float(np.mean([x[0] for x in scores])),
        "ssim": float(np.mean([x[1] for x in scores])),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main(renderer=render):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["pixelsplat"])
    parser.add_argument("--output-dir", required=True, type=Path)
    output = parser.parse_args().output_dir
    dataset = output / "re10k_subset"
    prepare(dataset)
    renderer(dataset, output)
    print(json.dumps(score(dataset, output / "re10k", AUTHOR_INDEX, output)))


if __name__ == "__main__":
    main()
