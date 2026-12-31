"""Run the upstream GenEval detector in the scoring image."""

import sys
from pathlib import Path
from subprocess import run

import mmdet
from torch.hub import download_url_to_file, get_dir

MODEL = "mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco"
URL = (
    f"https://download.openmmlab.com/mmdetection/v2.0/mask2former/{MODEL}/"
    f"{MODEL}_20220504_001756-743b7d99.pth"
)


def detect(images, results, *, options=()):
    checkpoint = Path(get_dir()) / "checkpoints" / f"{MODEL}.pth"
    if not checkpoint.exists():
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        download_url_to_file(URL, str(checkpoint), hash_prefix="743b7d99")
    config = Path(mmdet.__file__).parent / ".mim/configs/mask2former" / f"{MODEL}.py"
    run(
        [
            sys.executable,
            "/opt/geneval/evaluation/evaluate_images.py",
            images,
            "--outfile",
            results,
            "--model-config",
            config,
            "--model-path",
            checkpoint.parent,
            *options,
        ],
        check=True,
    )


if __name__ == "__main__":
    images, results, *options = sys.argv[1:]
    detect(images, results, options=options)
