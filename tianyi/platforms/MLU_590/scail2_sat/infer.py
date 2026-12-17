"""Generate pose-driven video with the SCAIL-2 SAT checkpoint."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

SOURCE = Path("/opt/tianyi/scail2-sat")
MODEL_CONFIG = "configs/video_model/Wan2.1-i2v-14Bsc-pose-xc-latent.yaml"
SAMPLER_CONFIG = "configs/sampling/wan_pose_14Bsc_xc_txt.yaml"
CONDITIONS = ("ref.png", "ref_mask.png", "rendered_v2.mp4", "rendered_mask_v2.mp4")


def stage_requests(requests, directory):
    lines = []
    for position, row in enumerate(requests):
        case = directory / f"sample-{position:05d}"
        case.mkdir()
        source = Path(row["condition"])
        for name in CONDITIONS:
            (case / name).symlink_to((source / name).resolve(strict=True))
        lines.append(f"{row['prompt']}@@{case}@@{row['seed']}")
    manifest = directory / "requests.txt"
    manifest.write_text("\n".join(lines) + "\n")
    return manifest


def sampler_config(directory, weights, manifest, sampling):
    checkpoint = directory / "model/1"
    checkpoint.mkdir(parents=True)
    filename = "fsdp2_rank_0000_checkpoint.pt"
    (checkpoint / filename).symlink_to(weights / "model/1" / filename)
    (checkpoint.parent / "latest").write_text("1\n")

    source = (SOURCE / MODEL_CONFIG).read_text()
    model = directory / "model.yaml"
    model.write_text(source.replace("/model/", f"{weights}/"))
    override = directory / "sampling.yaml"
    OmegaConf.save(
        {
            "args": {
                **sampling,
                "input_file": str(manifest),
                "load": str(checkpoint.parent),
            }
        },
        override,
    )
    return model, override


def generate(requests, config):
    weights = Path(snapshot_download(**config["checkpoint"]))
    with TemporaryDirectory(prefix="scail2-") as temp:
        directory = Path(temp)
        manifest = stage_requests(requests, directory)
        model, override = sampler_config(
            directory, weights, manifest, config["sampling"]
        )
        results = directory / "videos"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                str(SOURCE / "sample_video.py"),
                "--base",
                model,
                SOURCE / SAMPLER_CONFIG,
                override,
                "--seed",
                "42",
                "--model-parallel-size",
                "2",
                "--output-dir",
                results,
            ],
            cwd=SOURCE,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
            check=True,
        )
        for position, row in enumerate(requests):
            name = f"sample-{position:05d}"
            target = Path(row["output"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(results / name / f"{name}_output_000000.mp4", target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path, help="JSONL requests")
    source.add_argument("--prompt")
    parser.add_argument(
        "--condition", type=Path, help="Prepared pose, reference and masks"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(line) for line in args.requests.read_text().splitlines()]
    else:
        if args.condition is None or args.output is None:
            parser.error("--prompt requires --condition and --output")
        requests = [vars(args)]
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    generate(requests, config)


if __name__ == "__main__":
    main()
