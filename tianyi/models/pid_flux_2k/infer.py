"""Upscale images in a JSONL manifest with NVIDIA's four-step FLUX PiD decoder."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from pid._src.inference.inference_utils import generate_tag_from_checkpoint


def upscale_manifest(manifest, output):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    snapshot = Path(
        snapshot_download(
            config["repo_id"],
            revision=config["revision"],
            allow_patterns=[config["decoder"], config["vae"]],
        )
    )
    checkpoint = snapshot / config["decoder"]
    output = output.resolve()
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pid._src.inference.from_clean",
            "--backbone",
            "flux",
            "--pid_ckpt_type",
            "2k",
            "--checkpoint_path",
            str(checkpoint),
            "--manifest",
            str(manifest.resolve()),
            "--output_dir",
            str(output),
            "--degrade_sigmas",
            "0.0",
            "--cfg_scale",
            "1",
            "--pid_inference_steps",
            "4",
            "--scale",
            "4",
            "--seed",
            "42",
            "--save_format",
            "png",
            f"+model.config.tokenizer.vae_pth={snapshot / config['vae']}",
        ],
        cwd=manifest.parent,
        env={**os.environ, "WANDB_MODE": "disabled"},
        check=True,
    )
    tag = generate_tag_from_checkpoint(str(checkpoint), {"cfg": 1.0, "steps": 4})
    return output / f"flux_{tag}" / "sigma_0.000"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(upscale_manifest(args.manifest, args.output_dir))


if __name__ == "__main__":
    main()
