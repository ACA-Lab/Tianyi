"""Measure 32-bit watermark recovery and embedding PSNR on ImageNetV2."""

import argparse
import io
import json
import math
import random
from importlib import import_module
from pathlib import Path
from statistics import mean, median

import torch
from PIL import Image
from torch.multiprocessing import spawn
from torchvision.utils import save_image

from evaluation.tar_images import fetch_images

ARCHIVE = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/d626240be2538720e83103a0e1178d24aca8b12c/imagenetv2-matched-frequency.tar.gz"


def score_shard(shard, groups, model_name, output, devices):
    device = torch.device("cuda", shard % devices)
    torch.cuda.set_device(device)
    infer = import_module(f"tianyi.models.{model_name}.infer")
    score_images(groups[shard], infer, device, output, output / f"shard-{shard}.jsonl")


def score_images(images, infer, device, output, records):
    model = infer.load_model(device)
    with records.open("w") as results:
        for i, path in images:
            rng = random.Random(42 + i)
            bits = [rng.getrandbits(1) for _ in range(32)]
            with Image.open(path) as source:
                cover = infer.image_tensor(source, device)
            embedded = infer.embed(model, cover, bits)
            marked = infer.to_rgb(embedded)
            mse = (marked - infer.to_rgb(cover)).square().mean().item()
            png = output / f"{i:03d}.png"
            save_image(marked.cpu(), png)
            clean = infer.recover(model, embedded)
            with Image.open(png) as image:
                buffer = io.BytesIO()
                image.save(buffer, format="JPEG", quality=75, optimize=False)
                buffer.seek(0)
                with Image.open(buffer) as jpeg:
                    compressed = infer.recover(model, infer.image_tensor(jpeg, device))
                resized = image.resize((192, 192), Image.Resampling.BICUBIC).resize(
                    (256, 256), Image.Resampling.BICUBIC
                )
                scaled = infer.recover(model, infer.image_tensor(resized, device))
            row = {
                "position": i,
                "seed": 42 + i,
                "message_bits": bits,
                "clean_recovered_bits": clean,
                "jpeg75_recovered_bits": compressed,
                "resize75_recovered_bits": scaled,
                "embedding_psnr_db": -10 * math.log10(mse) if mse else 99.0,
            }
            results.write(json.dumps(row) + "\n")


def summarize(rows):
    psnr = [row["embedding_psnr_db"] for row in rows]
    metrics = {
        "samples": len(rows),
        "embedding_psnr_db_mean": mean(psnr),
        "embedding_psnr_db_median": median(psnr),
    }
    for condition in ("clean", "jpeg75", "resize75"):
        hits = [
            sum(
                a == b
                for a, b in zip(
                    row["message_bits"], row[f"{condition}_recovered_bits"], strict=True
                )
            )
            for row in rows
        ]
        metrics[f"{condition}_bit_accuracy_micro"] = sum(hits) / (32 * len(hits))
        metrics[f"{condition}_exact_messages"] = hits.count(32)
    return metrics


def prepare_images(output):
    rows = [
        json.loads(line)
        for line in Path(__file__).with_name("images.jsonl").read_text().splitlines()
    ]
    return list(enumerate(fetch_images(ARCHIVE, rows, output / "inputs")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--devices", type=int, choices=(1, 4), default=4)
    args = parser.parse_args()
    images = prepare_images(args.output_dir)
    groups = [images[i : i + 25] for i in range(0, len(images), 25)]
    scoring = (groups, args.model, args.output_dir, args.devices)
    if args.devices == 1:
        for shard in range(len(groups)):
            score_shard(shard, *scoring)
    else:
        spawn(score_shard, args=scoring, nprocs=len(groups))
    records = [
        json.loads(line)
        for shard in range(len(groups))
        for line in (args.output_dir / f"shard-{shard}.jsonl").read_text().splitlines()
    ]
    metrics = summarize(records)
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics))


if __name__ == "__main__":
    main()
