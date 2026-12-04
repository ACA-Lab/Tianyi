"""Generate image-conditioned AlayaWorld clips on four A100 GPUs."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from huggingface_hub import hf_hub_download, snapshot_download

AUTHOR = Path("/opt/tianyi/alayaworld")
MODEL = Path(__file__).resolve().parent


def generate(requests, config):
    settings = yaml.safe_load((MODEL / "infer.yaml").read_text(encoding="utf-8"))
    settings["paths"].update(
        model=hf_hub_download(**config["weights"]),
        gemma=snapshot_download(**config["gemma"]),
        da3_model=snapshot_download(**config["depth"]),
        da3_repo="/opt/tianyi/da3",
    )

    with TemporaryDirectory(prefix="alayaworld-") as directory:
        work = Path(directory)
        settings["paths"]["da3_cache"] = str(work / "hf_cache")
        recipe = work / "infer.yaml"
        recipe.write_text(yaml.safe_dump(settings), encoding="utf-8")

        for index, request in enumerate(requests):
            case = work / f"case{index:03d}"
            image = Path(request["image"]).resolve()
            case.with_name(case.name + "_image" + image.suffix).symlink_to(image)
            case.with_name(case.name + "_camera.pt").symlink_to(
                AUTHOR / "playground/case1/case1_camera.pt"
            )
            case.with_name(case.name + "_prompt.txt").write_text(
                request["prompt"], encoding="utf-8"
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc_per_node={config['gpu_count']}",
                    "-m",
                    "inference.run",
                    "--input",
                    case,
                    "--cfg",
                    recipe,
                    "--output-dir",
                    work,
                    "--rounds",
                    str(config["rounds"]),
                    "--seed",
                    str(request["seed"]),
                    "--compile",
                    "none",
                    "--no-flex-attn",
                    "--no-joystick",
                    "--skill-sec",
                    "0",
                ],
                cwd=AUTHOR,
                check=True,
            )
            output = Path(request["output"])
            output.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(work / f"{case.name}_rounds-{config['rounds']}.mp4", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument(
        "--requests", type=Path, help="JSONL with image, prompt, seed and output"
    )
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("/outputs/alayaworld.mp4"))
    args = parser.parse_args()

    if args.requests:
        with args.requests.open(encoding="utf-8") as file:
            requests = [json.loads(line) for line in file]
    else:
        if args.prompt is None:
            parser.error("--image requires --prompt")
        requests = [vars(args)]

    config = json.loads((MODEL / "config.json").read_text(encoding="utf-8"))
    generate(requests, config)


if __name__ == "__main__":
    main()
