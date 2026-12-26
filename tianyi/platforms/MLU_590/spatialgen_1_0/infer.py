"""Generate a SpatialGen scene as a point cloud and rendered views."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import snapshot_download

SOURCE = Path("/opt/tianyi/spatialgen")


def generate(scene, output, seed, config):
    scene = scene.resolve()
    output = output.resolve()
    checkpoint = snapshot_download(**config["checkpoint"])
    with TemporaryDirectory(prefix="spatialgen-") as directory:
        split = Path(directory) / "split.txt"
        split.write_text(f"{scene.name}\n")
        options = {
            **config["sampling"],
            "pretrained_model_name_or_path": checkpoint,
            "test_data_dir": str(scene.parent),
            "test_split_file": str(split),
        }
        subprocess.run(
            [
                sys.executable,
                "src/inference_sd.py",
                "--config_file",
                "configs/test_spatialgen_sd21.yaml",
                "--tag",
                "spatialgen",
                "--infer_tag",
                "i2s",
                "--seed",
                str(seed),
                "--guidance_scale",
                str(config["guidance_scale"]),
                "--scene_id",
                scene.name,
                "--output_dir",
                output,
                "--allow_tf32",
                "--core-only",
                *(f"opt.{name}={json.dumps(value)}" for name, value in options.items()),
            ],
            cwd=SOURCE,
            check=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    generate(args.scene, args.output_dir, args.seed, config)


if __name__ == "__main__":
    main()
