"""Generate a refined 3D character from a transparent front-view image."""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download
from omegaconf import OmegaConf
from PIL import Image
from torch.hub import download_url_to_file, get_dir

SOURCE = Path("/opt/tianyi/stdgen")
REPO = "hyz317/StdGEN"
REVISION = "8d12f6e3e279a2aac9bb957236c1e8e3c13549c0"
CANONICAL = "StdGEN-canonicalize-1024"
MULTIVIEW = "StdGEN-multiview-1024"
SLRM = "StdGEN-mesh-slrm.pth"
SAM = "sam_vit_h_4b8939.pth"


def assets():
    checkpoint = Path(
        snapshot_download(
            REPO,
            revision=REVISION,
            allow_patterns=[f"{CANONICAL}/*", f"{MULTIVIEW}/*", SLRM],
            ignore_patterns=[
                "*/unet-old/*",
                "*/model.fp16.safetensors",
                "*/pytorch_model.fp16.bin",
                "*/diffusion_pytorch_model.fp16.*",
            ],
        )
    )
    dino = snapshot_download(
        "facebook/dino-vitb16",
        revision="f205d5d8e640a89a2b8ef0369670dfc37cc07fc2",
        allow_patterns=["config.json", "preprocessor_config.json"],
    )
    sam = Path(get_dir()) / "checkpoints" / SAM
    if not sam.exists():
        sam.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(
            f"https://dl.fbaipublicfiles.com/segment_anything/{SAM}",
            str(sam),
            hash_prefix="a7bf3b02f3ebf1267aba913ff637d9a2d5c33d3173bb679e46d9f338c26f262e",
        )
    return checkpoint, dino, sam


def generate(image, output, seed):
    with Image.open(image) as rgba:
        if rgba.mode != "RGBA" or rgba.getextrema()[3][0] == 255:
            raise ValueError("Expected a transparent RGBA front view")
    checkpoint, dino, sam = assets()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        work = Path(directory)
        (work / "configs").mkdir()
        (work / "ckpt").mkdir()
        (work / "ckpt" / SAM).symlink_to(sam)
        (work / "input").mkdir()
        (work / "multiview").symlink_to(SOURCE / "multiview", target_is_directory=True)
        rgba_path = work / "input" / "character.png"
        with Image.open(image) as rgba:
            rgba.save(rgba_path)
        canonical = OmegaConf.load(SOURCE / "configs/canonicalization-infer.yaml")
        canonical.pretrained_model_path = str(checkpoint / CANONICAL)
        OmegaConf.save(canonical, work / "configs/canonicalization.yaml")
        slrm = OmegaConf.load(SOURCE / "configs/mesh-slrm-infer.yaml")
        slrm.model_config.params.encoder_model_name = dino
        slrm.infer_config.model_path = str(checkpoint / SLRM)
        OmegaConf.save(slrm, work / "configs/mesh-slrm-infer.yaml")
        env = {**os.environ, "STDGEN_SEED": str(seed)}
        commands = [
            [
                SOURCE / "infer_canonicalize.py",
                "--config",
                "configs/canonicalization.yaml",
                "--input_dir",
                "input",
                "--output_dir",
                "canonical",
                "--seed",
                str(seed),
            ],
            [
                SOURCE / "infer_multiview.py",
                "--pretrained_path",
                checkpoint / MULTIVIEW,
                "--input_dir",
                "canonical",
                "--output_dir",
                "views",
                "--seed",
                str(seed),
                "--num_views",
                "6",
                "--num_levels",
                "3",
                "--height",
                "1024",
                "--width",
                "576",
                "--low_vram",
            ],
            [
                SOURCE / "infer_slrm.py",
                "--input_dir",
                "views",
                "--output_dir",
                "slrm",
            ],
            [
                Path(__file__).with_name("_refine.py"),
                "--input_mv_dir",
                "views",
                "--input_obj_dir",
                "slrm",
                "--output_dir",
                "refined",
                "--no_decompose",
            ],
        ]
        for command in commands:
            subprocess.run([sys.executable, *command], cwd=work, env=env, check=True)
        shutil.copyfile(
            work / "refined/character/out_nodecomp.glb", output / "character.glb"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/stdgen"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.image.resolve(), args.output_dir.resolve(), args.seed)


if __name__ == "__main__":
    main()
