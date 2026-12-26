"""Evaluate teacher-forced commaVQ token likelihood on the nuScenes mini validation split."""

import argparse
import json
import math
from importlib import import_module
from itertools import groupby
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

from evaluation.tar_images import fetch_images

NUSCENES = "https://www.nuscenes.org/data/v1.0-mini.tgz"


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(s)
        for s in Path(__file__).with_name("frames.jsonl").read_text().splitlines()
    ]
    files = fetch_images(NUSCENES, rows, args.output_dir / "frames")
    infer = import_module(f"tianyi.models.{args.model}.infer")
    torch.set_num_threads(4)
    directory = infer.checkpoint()
    codes = infer.encode_frames(directory, files, device=device)
    model = infer.load_gpt(directory, device=device)
    samples = []
    with (args.output_dir / "windows.jsonl").open("w") as output:
        for scene, group in groupby(range(len(rows)), key=lambda i: rows[i]["scene"]):
            indices = list(group)
            for start in range(len(indices) - 19):
                window = indices[start : start + 20]
                seed = 42 + len(samples)
                torch.manual_seed(seed)
                logits, target = infer.target_logits(model, codes[window])
                nll = cross_entropy(logits, target, reduction="none").mean().item()
                item = {
                    "scene": scene,
                    "start_index": start,
                    "target_timestamp_us": rows[window[-1]]["timestamp_us"],
                    "seed": seed,
                    "tokens": target.numel(),
                    "nll": nll,
                }
                samples.append(item)
                output.write(json.dumps(item) + "\n")
    mean = float(np.mean([s["nll"] for s in samples], dtype=np.float64))
    result = {
        "windows": len(samples),
        "tokens": sum(s["tokens"] for s in samples),
        "mean_nll": mean,
        "perplexity": math.exp(mean),
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
