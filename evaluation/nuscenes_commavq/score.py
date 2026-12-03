"""Evaluate teacher-forced commaVQ token likelihood on the nuScenes mini validation split."""

import argparse
import hashlib
import json
import math
import tarfile
from importlib import import_module
from itertools import groupby
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch
from torch.nn.functional import cross_entropy

NUSCENES = "https://www.nuscenes.org/data/v1.0-mini.tgz"


def fetch_frames(rows, directory):
    needed = {row["path"]: row["sha256"] for row in rows}
    for name, digest in needed.copy().items():
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            del needed[name]
    if needed:
        with (
            urlopen(NUSCENES) as response,
            tarfile.open(fileobj=response, mode="r|gz") as archive,
        ):
            for member in archive:
                if member.name in needed:
                    data = archive.extractfile(member).read()
                    if hashlib.sha256(data).hexdigest() != needed.pop(member.name):
                        raise ValueError(
                            f"nuScenes frame differs from the frozen split: {member.name}"
                        )
                    path = directory / member.name
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                    if not needed:
                        break
        if needed:
            raise FileNotFoundError(
                f"{len(needed)} selected CAM_FRONT frames are missing from nuScenes"
            )
    return [directory / row["path"] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = [
        json.loads(s)
        for s in Path(__file__).with_name("frames.jsonl").read_text().splitlines()
    ]
    files = fetch_frames(rows, args.output_dir / "frames")
    infer = import_module(f"tianyi.models.{args.model}.infer")
    torch.set_num_threads(4)
    directory = infer.checkpoint()
    codes = infer.encode_frames(directory, files)
    model = infer.load_gpt(directory)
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
