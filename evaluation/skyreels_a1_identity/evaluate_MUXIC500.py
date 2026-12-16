"""Generate the SkyReels-A1 example on MetaX C500 and score identity on CPU."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.request import urlretrieve

from evaluation.skyreels_a1_identity.evaluate import ASSETS, ROOT, SOURCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/skyreels_a1_muxic500"
    )
    output = parser.parse_args().output_dir.resolve()
    for name, digest in ASSETS.items():
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            urlretrieve(f"{SOURCE}/assets/{name}", target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected SkyReels-A1 example file: {target}")

    env = dict(os.environ, TIANYI_OUTPUT_DIR=str(output))
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MUXI_C500/skyreels_a1/run.sh",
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
    env["TIANYI_MUXI_OMP_NUM_THREADS"] = "6"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/skyreels-a1/deps:/opt/tianyi/insightface:"
        "/opt/tianyi/da3:/opt/tianyi/hairfastgan/deps"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "--cpu",
            "-m",
            "evaluation.skyreels_a1_identity.score",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
