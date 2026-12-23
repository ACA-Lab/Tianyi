import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

from tianyi.models.modelscope_files import download_files

REPO_ID = "facebook/ShapeR"
REVISION = "a7ffd10934ba5057c521208651c1a11446ad6f30"
UPSTREAM = Path("/opt/tianyi/shaper/infer_shape.py")


def initial_noise(shape, device):
    import torch

    from tianyi.platforms.MLU_590.a100_noise import normal_noise

    noise, _ = normal_noise(613, math.prod(shape))
    return torch.from_numpy(noise).reshape(shape).to(device)


def reconstruct(sample, output_dir, preset):
    checkpoints = Path(
        snapshot_download(
            REPO_ID,
            revision=REVISION,
            allow_patterns=[
                "019-0-bfloat16.ckpt",
                "vae-088-0-bfloat16.ckpt",
                "dinov2_vitl14_reg4_pretrain.pth",
                "config.yaml",
                "vae-config.yaml",
            ],
        )
    )
    bases = json.loads(
        (Path(__file__).resolve().parents[3] / "models" / "lora_bases.json").read_text(
            encoding="utf-8"
        )
    )
    source = bases["flux_1_dev"]["checkpoint"]
    clip_files = {
        name: digest
        for name, digest in source["files"].items()
        if name.startswith(("text_encoder/", "tokenizer/"))
    }
    clip = download_files(source["repo_id"], source["revision"], clip_files)
    with TemporaryDirectory(prefix="shaper-") as directory:
        work = Path(directory)
        (work / "checkpoints").symlink_to(checkpoints, target_is_directory=True)
        (work / "clip").mkdir()
        for name in clip_files:
            (work / "clip" / Path(name).name).symlink_to(clip / name)
        subprocess.run(
            [
                sys.executable,
                str(UPSTREAM),
                "--input_pkl",
                str(sample.absolute()),
                "--is_local_path",
                "--config",
                preset,
                "--output_dir",
                str(output_dir.resolve()),
            ],
            cwd=directory,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(
        description="Reconstruct a mesh from ShapeR observations."
    )
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Preprocessed ShapeR sample from a trusted source.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--preset", choices=("speed", "balance", "quality"), default="balance"
    )
    args = parser.parse_args()
    reconstruct(args.input, args.output_dir, args.preset)


if __name__ == "__main__":
    main()
