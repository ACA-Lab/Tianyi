"""Evaluate iNaturalist image-text retrieval with MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNTIMES = {
    "clip_vit_l14": "--clip-retrieval",
    "laion_clip_h14": "--inat-retrieval",
    "metaclip_h14": "--inat-retrieval",
    "siglip_so400m_384": "--inat-retrieval",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=RUNTIMES, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "inaturalist_text-mlu590"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            RUNTIMES[args.model],
            "-c",
            "from evaluation.inaturalist_text.score import main; "
            "main(model_package='tianyi.platforms.MLU_590')",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
