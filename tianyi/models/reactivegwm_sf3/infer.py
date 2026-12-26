"""Generate the six SF3 validation clips with ReactiveGWM Transfer."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlretrieve

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image


def download_source(source, work):
    revision = source["revision"]
    prefix = f"ReactiveGWM-{revision}"
    tarball = work / "source.tar.gz"
    package = work / "ReactiveGWM_Code"
    package.mkdir()
    urlretrieve(
        f"https://codeload.github.com/{source['repo']}/tar.gz/{revision}", tarball
    )
    subprocess.run(
        [
            "tar",
            "-xzf",
            tarball,
            "-C",
            package,
            "--strip-components=1",
            f"{prefix}/__init__.py",
            f"{prefix}/inference",
        ],
        check=True,
    )
    return package


def generate(config, output, positions, work, device, prepare_source):
    package = prepare_source(config["source"], work)
    sys.path.insert(0, str(work))
    from ReactiveGWM_Code.inference import NEG_PROMPT, SFPipeline
    from ReactiveGWM_Code.inference.utils import save_mp4

    examples = package / "inference/examples/SF3"
    output.mkdir(parents=True, exist_ok=True)
    if 0 in positions:
        shutil.copyfile(examples / "SF3.png", output / "reference.png")

    snapshot = Path(snapshot_download(**config["base"]))
    base = work / "base"
    ti2v = base / "Wan-AI/Wan2.2-TI2V-5B"
    ti2v.parent.mkdir(parents=True)
    ti2v.symlink_to(snapshot, target_is_directory=True)
    # The upstream loader expects the shared UMT5 files under its Wan2.1 path.
    tokenizer = base / "Wan-AI/Wan2.1-T2V-1.3B/google/umt5-xxl"
    tokenizer.parent.mkdir(parents=True)
    tokenizer.symlink_to(snapshot / "google/umt5-xxl", target_is_directory=True)
    pipeline = SFPipeline.from_pretrained(
        base_model_dir=str(base),
        checkpoint_path=hf_hub_download(**config["checkpoint"]),
        variant="sf3",
        torch_dtype=torch.bfloat16,
    ).to(device)
    with Image.open(examples / "SF3.png") as image, torch.inference_mode():
        image = image.convert("RGB")
        for position in positions:
            case = examples / config["cases"][position]
            result = pipeline(
                image=image,
                actions_parquet=str(case / "actions.parquet"),
                prompt=(case / "prompt.txt").read_text().strip(),
                negative_prompt=NEG_PROMPT,
                seed=42 + position,
                **config["sampling"],
            )
            save_mp4(
                result.frames[0], str(output / f"{position:02d}.mp4"), fps=config["fps"]
            )


def main(*, device="cuda", prepare_source=download_source):
    config = json.loads(Path(__file__).with_name("config.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs"))
    parser.add_argument(
        "--positions", nargs="+", type=int, choices=range(len(config["cases"]))
    )
    args = parser.parse_args()
    positions = (
        args.positions if args.positions is not None else range(len(config["cases"]))
    )
    with TemporaryDirectory(prefix="reactivegwm-") as directory:
        generate(
            config, args.output_dir, positions, Path(directory), device, prepare_source
        )


if __name__ == "__main__":
    main()
