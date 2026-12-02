"""Reconstruct one textured GLB with the 3DTopia-XL single-view checkpoint."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download
from PIL import Image

AUTHOR = Path("/opt/3dtopia-xl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = json.loads(Path(__file__).with_name("config.json").read_text())
    weights = {
        key: hf_hub_download(
            config["repo_id"], filename=config[key], revision=config["revision"]
        )
        for key in ("dit_checkpoint", "vae_checkpoint")
    }
    with TemporaryDirectory(prefix="3dtopia-xl-") as temporary:
        work = Path(temporary)
        inputs = work / "input"
        inputs.mkdir()
        with Image.open(args.image) as source:
            image = source.convert("RGBA")
            if image.getchannel("A").getextrema()[0] == 255:
                # The formal GSO rendering is passed as an RGBA image with constant alpha 254.
                image.putalpha(254)
            image.save(inputs / "object.png")
        subprocess.run(
            [
                sys.executable,
                "-u",
                "inference.py",
                "configs/inference_dit.yml",
                f"checkpoint_path={weights['dit_checkpoint']}",
                f"model.vae_checkpoint_path={weights['vae_checkpoint']}",
                f"inference.input_dir={inputs}",
                f"global_seed={args.seed}",
                f"root_data_dir={work}",
            ],
            cwd=AUTHOR,
            check=True,
        )
        mesh = work / "inference/3dtopia-xl-sview/inference_folder/object/pbr_mesh.glb"
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(mesh, args.output)


if __name__ == "__main__":
    main()
