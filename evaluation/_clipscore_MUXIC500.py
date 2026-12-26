"""Run the frozen SD3.5 Large text-to-image CLIPScore protocol on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("/outputs")
MODEL = "stable_diffusion_3_5_large"


def benchmark(module, dataset, prompts, first_seed, *, args=None):
    if args is None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output-dir", type=Path)
        parser.add_argument("--score-only", action="store_true")
        parser.add_argument("--prepare", action="store_true", help=argparse.SUPPRESS)
        args = parser.parse_args()

    if args.prepare:
        images = OUTPUT / "images"
        images.mkdir(exist_ok=True)
        with (OUTPUT / "requests.jsonl").open("w") as requests:
            for index, prompt in enumerate(prompts()):
                row = {
                    "prompt": prompt,
                    "seed": first_seed + index,
                    "output": str(images / f"{index:05d}.png"),
                }
                requests.write(json.dumps(row) + "\n")
        return

    output = args.output_dir or ROOT / "outputs" / MODEL / f"{dataset}_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    runner = ROOT / "scripts/run_muxic500.sh"
    if not args.score_only:
        subprocess.run(
            [runner, "--cpu", "-m", module, "--prepare"], env=env, check=True
        )
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500" / MODEL / "run.sh",
                "--requests",
                "/outputs/requests.jsonl",
            ],
            env=env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/hairfastgan/openai-clip:/opt/tianyi/pixart-caption:/opt/tianyi/hairfastgan/deps"
    )
    subprocess.run(
        [runner, "-m", "evaluation._clipscore_MUXIC500"], env=env, check=True
    )


def score(rows):
    import clip
    import numpy as np
    import torch
    from PIL import Image

    cache = Path(torch.hub.get_dir()) / "checkpoints"
    model, preprocess = clip.load("ViT-L/14", device="cuda", download_root=str(cache))
    values = []
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            batch = rows[start : start + 32]
            images = []
            for row in batch:
                with Image.open(row["output"]) as image:
                    images.append(preprocess(image.convert("RGB")))
            tokens = clip.tokenize([row["prompt"] for row in batch], truncate=True)
            image_features = model.encode_image(torch.stack(images).to("cuda"))
            text_features = model.encode_text(tokens.to("cuda"))
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
            similarities = (image_features * text_features).sum(dim=-1) * 100
            values.extend(similarities.float().cpu().tolist())
    values = np.asarray(values, dtype=np.float64)
    return {
        "count": len(values),
        "mean": float(values.mean()),
        "median": float(np.median(values)),
        "std": float(values.std()),
        "p05": float(np.quantile(values, 0.05)),
        "p95": float(np.quantile(values, 0.95)),
    }


if __name__ == "__main__":
    requests = [
        json.loads(line)
        for line in (OUTPUT / "requests.jsonl").read_text().splitlines()
    ]
    (OUTPUT / "clipscore.json").write_text(json.dumps(score(requests), indent=2) + "\n")
