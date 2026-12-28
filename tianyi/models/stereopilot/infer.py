"""Generate the alternate stereo view of a monocular video."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import torch
from huggingface_hub import hf_hub_download, snapshot_download


def prepare_source(work, revision):
    archive = work / "source.tar.gz"
    urlretrieve(
        f"https://codeload.github.com/KlingAIResearch/StereoPilot/tar.gz/{revision}",
        archive,
    )
    prefix = f"StereoPilot-{revision}"
    subprocess.run(
        [
            "tar",
            "-xzf",
            archive,
            "-C",
            work,
            "--strip-components=1",
            f"{prefix}/models",
            f"{prefix}/utils",
            f"{prefix}/submodules/Wan2_1/wan",
        ],
        check=True,
    )
    sys.path[:0] = [str(work), str(work / "submodules/Wan2_1")]


def generate(config, requests, *, device="cuda:0"):
    from models.StereoPilot import StereoPilotPipeline
    from utils.common import cache_video

    checkpoint = hf_hub_download(**config["checkpoint"])
    pipeline = StereoPilotPipeline(
        {
            "model": {
                "type": "stereopilot",
                "ckpt_path": snapshot_download(**config["base"]),
                "transformer_path": checkpoint,
                "pretrained_path": checkpoint,
                "dtype": torch.bfloat16,
                "transformer_dtype": torch.bfloat16,
            }
        }
    )
    pipeline.load_diffusion_model()
    pipeline.register_custom_op()
    pipeline.transformer.eval().to(device)
    pipeline.vae.model.to(device)
    pipeline.text_encoder.model.to(device)

    with torch.no_grad():
        for request in requests:
            video = pipeline.sample(
                prompt=request["prompt"],
                video_condition=str(request["video"]),
                seed=request["seed"],
                **config["sampling"],
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            if (
                cache_video(
                    video[None],
                    save_file=str(output),
                    fps=config["fps"],
                    nrow=1,
                    normalize=True,
                    value_range=(-1, 1),
                )
                is None
            ):
                raise RuntimeError(f"StereoPilot could not save {output}")


def read_requests():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--requests", type=Path)
    source.add_argument("--video", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.requests:
        requests = [json.loads(row) for row in args.requests.read_text().splitlines()]
    elif args.prompt is not None and args.output:
        requests = [vars(args)]
    else:
        parser.error("--video requires --prompt and --output")

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    return config, requests


def main():
    config, requests = read_requests()
    with TemporaryDirectory(prefix="stereopilot-") as directory:
        prepare_source(Path(directory), config["source_revision"])
        generate(config, requests)


if __name__ == "__main__":
    main()
