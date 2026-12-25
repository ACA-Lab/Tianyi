"""Animate a reference character with an AniDoc driving clip."""

import argparse
import json
import os
import runpy
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from huggingface_hub import snapshot_download
from torch.hub import download_url_to_file, get_dir

from tianyi.models.modelscope_files import download_files

LIGHTGLUE_RELEASE = "https://github.com/cvg/LightGlue/releases/download/v0.1_arxiv"


def download_lightglue(files):
    directory = Path(get_dir()) / "checkpoints" / "lightglue-v0.1_arxiv"
    directory.mkdir(parents=True, exist_ok=True)
    for name, sha256 in files.items():
        path = directory / name
        if not path.is_file():
            download_url_to_file(f"{LIGHTGLUE_RELEASE}/{name}", str(path), sha256)
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import lineart_extractor.annotator.lineart as lineart

    checkpoints = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
    model = Path(snapshot_download(**checkpoints["anidoc"])) / "anidoc"
    base = download_files(**checkpoints["svd"])
    tracker = download_files(**checkpoints["cotracker"])
    lightglue = download_lightglue(checkpoints["lightglue"])
    lineart.annotator_ckpts_path = str(download_files(**checkpoints["lineart"]))
    entry = (
        Path(os.environ["TIANYI_ANIDOC_SOURCE"]) / "scripts_infer/anidoc_inference.py"
    )
    sys.argv = [
        str(entry),
        "--pretrained_model_name_or_path",
        str(base),
        "--pretrained_unet",
        str(model),
        "--controlnet_model_name_or_path",
        str(model / "controlnet"),
        "--ref_image",
        str(args.reference.resolve()),
        "--control_image",
        str(args.control.resolve()),
        "--output_dir",
        str(args.output_dir.resolve()),
        "--all_sketch",
        "--matching",
        "--tracking",
        "--max_points",
        "10",
        "--seed",
        str(args.seed),
    ]

    # The author entry reads CoTracker and LightGlue paths relative to its working directory.
    with TemporaryDirectory() as scratch:
        work = Path(scratch)
        (work / "pretrained_weights").mkdir()
        (work / "pretrained_weights/cotracker2.pth").symlink_to(
            tracker / "cotracker2.pth"
        )
        (work / "LightGlue").mkdir()
        (work / "LightGlue/ckpts").symlink_to(lightglue, target_is_directory=True)
        cwd = Path.cwd()
        os.chdir(work)
        try:
            # The author samples matching points with NumPy before seeding Torch.
            np.random.seed(args.seed)
            runpy.run_path(str(entry), run_name="__main__")
        finally:
            os.chdir(cwd)


if __name__ == "__main__":
    main()
