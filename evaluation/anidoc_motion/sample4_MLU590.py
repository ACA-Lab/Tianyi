"""Prepare the same sample4 inputs as the A100 motion evaluation."""

import subprocess
import sys
from pathlib import Path

from torch.hub import download_url_to_file

from .evaluate import DATA, FIXTURES

if __name__ == "__main__":
    work = Path("/outputs")
    for name, sha256 in FIXTURES.items():
        path = work / name
        if not path.is_file():
            download_url_to_file(f"{DATA}/{name}", str(path), sha256)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tianyi.platforms.MLU_590.anidoc.infer",
            "--reference",
            work / "sample4.png",
            "--control",
            work / "sample4.mp4",
            "--output-dir",
            work,
            "--seed",
            "42",
        ],
        check=True,
    )
