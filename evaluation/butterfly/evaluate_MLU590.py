"""Generate on MLU590 and score the frozen butterfly distribution on CPU."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = (
    "ceyda_butterfly_gan",
    "nileshsy_butterflies_64",
    "ffxxxx_butterflies_32",
    "herooooooooo_butterflies_32",
    "hongyu_butterflies_32",
    "plants_butterflies_128",
    "sd_class_butterflies_32",
    "tenperformer_butterfly_diffusion",
    "whywexist111_butterflies_32",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    config = Path("tianyi/models") / args.model / "config.json"
    scheme = json.loads((ROOT / config).read_text())["evaluation"]
    output = args.output_dir or Path("outputs") / args.model / "butterfly-mlu590"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    subprocess.run(
        [
            ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh",
            "--seed",
            "42",
            "--count",
            str(scheme.get("generated_count", 100)),
            "--output-dir",
            "/outputs/generated",
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--clean-fid-cpu",
            "-m",
            "evaluation.butterfly._score",
            config,
        ],
        env={**env, "TIANYI_CLEAN_FID_THREADS": "4"},
        check=True,
    )


if __name__ == "__main__":
    main()
