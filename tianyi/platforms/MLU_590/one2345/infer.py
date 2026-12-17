"""Generate a colored mesh from one RGB image with One-2-3-45."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pooch
from huggingface_hub import snapshot_download

SOURCE = Path("/opt/tianyi/one2345")
CONFIG = Path(__file__).with_name("config.json")


def checkpoints():
    config = json.loads(CONFIG.read_text())
    root = Path(
        snapshot_download(**config["model"], allow_patterns=list(config["files"]))
    )
    for filename, digest in config["files"].items():
        with (root / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected One-2-3-45 checkpoint: {filename}")
    mask = pooch.retrieve(**config["u2net"], path=Path(os.environ["HF_HOME"]) / "u2net")
    os.environ["U2NET_HOME"] = str(Path(mask).parent)
    return root


def reconstruct(output, weights):
    source = SOURCE / "reconstruction"
    with TemporaryDirectory() as directory:
        checkpoints = Path(directory) / "exp/lod0/checkpoints"
        checkpoints.mkdir(parents=True)
        name = "ckpt_215000.pth"
        (checkpoints / name).symlink_to(
            weights / "SparseNeuS_demo_v1/exp/lod0/checkpoints" / name
        )
        subprocess.run(
            [
                sys.executable,
                source / "exp_runner_generic_blender_val.py",
                "--specific_dataset_name",
                output,
                "--mode",
                "export_mesh",
                "--conf",
                source / "confs/one2345_lod0_val_demo.conf",
                "--resolution",
                "128",
            ],
            cwd=directory,
            check=True,
        )
    if not (output / "mesh.ply").is_file():
        raise FileNotFoundError(output / "mesh.ply")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/one2345"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    weights = checkpoints()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Release Zero123 and SAM before allocating the SparseNeuS volume.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tianyi.platforms.MLU_590.one2345.views",
            args.image.resolve(),
            output,
            str(args.seed),
            weights,
        ],
        cwd=SOURCE,
        check=True,
    )
    reconstruct(output, weights)


if __name__ == "__main__":
    main()
