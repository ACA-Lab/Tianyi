"""Run HunyuanPortrait generation and ArcFace identity scoring on MLU590."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["hunyuan_portrait"])
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or Path("outputs") / args.model / "identity15-mlu590"
    subprocess.run(
        [
            ROOT / "scripts/run_mlu590.sh",
            "--hunyuan-portrait",
            "-c",
            "from evaluation.hunyuan_portrait_identity.evaluate import main; "
            'main(inference_module="tianyi.platforms.MLU_590.hunyuan_portrait.infer")',
            "--work-dir",
            "/outputs",
        ],
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )


if __name__ == "__main__":
    main()
