"""Generate 81-frame RAVEN clips with the author's validation entrypoint."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download, snapshot_download

AUTHOR_ROOT = Path("/opt/tianyi/raven")
MODEL_DIR = Path(__file__).resolve().parent


def launch(config, overrides):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=1",
            MODEL_DIR / "author_cli.py",
            "--config",
            config,
            *overrides,
        ],
        cwd=AUTHOR_ROOT,
        check=True,
    )


def generate(request, checkpoint, base, validate=launch):
    output = Path(request["output"]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as folder:
        directory = Path(folder)
        prompts = directory / "prompt.txt"
        prompts.write_text(request["prompt"] + "\n", encoding="utf-8")
        overrides = [
            "validation.prompt_file",
            prompts,
            "data.args.paths.0",
            prompts,
            "validation.seed",
            str(request["seed"]),
            "persistence.output_dir",
            directory,
            "models.backbone.weight.path",
            checkpoint,
            "models.vae.weight.path",
            base / "Wan2.1_VAE.pth",
            "models.tokenizer.args.pretrained_model_name_or_path",
            base / "google/umt5-xxl",
            "models.text_encoder.weight.path",
            base / "models_t5_umt5-xxl-enc-bf16.pth",
        ]
        validate(MODEL_DIR / "trial.yaml", overrides)
        (video,) = directory.rglob("prompt0000*.mp4")
        video.replace(output)


def main(validate=launch):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument(
        "--requests", type=Path, help="JSONL with prompt, seed and output"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/raven.mp4"))
    args = parser.parse_args()

    if args.requests:
        with args.requests.open() as file:
            requests = [json.loads(line) for line in file]
    else:
        requests = [vars(args)]

    config = json.loads((MODEL_DIR / "config.json").read_text())
    checkpoint = hf_hub_download(**config["checkpoint"])
    base = Path(snapshot_download(**config["base"]))
    for request in requests:
        generate(request, checkpoint, base, validate)


if __name__ == "__main__":
    main()
