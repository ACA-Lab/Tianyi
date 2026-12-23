"""Generate the SkyReels-A1 author example and score ArcFace identity similarity."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

ROOT = Path(__file__).resolve().parents[2]
SOURCE = "https://raw.githubusercontent.com/SkyworkAI/SkyReels-A1/ff6892892e1406f6f8c6e8164544b4c374824a8e"
ASSETS = {
    "ref_images/1.png": "93429c6e7408723b04f3681cc06ac98072f8ce4fd69476ee612466a335ca152c",
    "driving_video/1.mp4": "b7da4f10cf9e692ba8c75848bacceb3c4d30ee8d3b07719435560c44a8da6544",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["skyreels_a1"])
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/skyreels_a1")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    for name, digest in ASSETS.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            urlretrieve(f"{SOURCE}/assets/{name}", target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(
                f"Author example differs from the evaluated input: {target}"
            )

    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590/skyreels_a1/run.sh",
            "--reference",
            "/outputs/ref_images/1.png",
            "--driving-video",
            "/outputs/driving_video/1.mp4",
            "--output",
            "/outputs/generated.mp4",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--skyreels-a1",
            "-m",
            "evaluation.skyreels_a1_identity.score_MLU590",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
