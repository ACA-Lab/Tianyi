"""Run the PST50 editing benchmark on MLU590."""

import argparse
import os
import subprocess
from functools import partial
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = (
    "qwen_2511_color_grade_transfer",
    "qwen_2511_style_transfer",
    "qwen_light_migration",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "pst50-mlu590"
    run = partial(
        subprocess.run,
        env={**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())},
        check=True,
    )
    container = ROOT / "scripts/run_mlu590.sh"
    settings = Path("tianyi/models") / args.model / "pst50.json"
    launcher = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    run([container, "-m", "evaluation.pst50._benchmark", "50", settings])
    run([launcher, "--requests", "/outputs/requests.jsonl"])
    if args.model == "qwen_2511_style_transfer":
        run(
            [
                container,
                "--imgedit-stock-457",
                "-m",
                "evaluation.imgedit._judge_MLU590",
                "--slow-image-processor",
            ]
        )
        return
    if args.model == "qwen_light_migration":
        run(
            [
                container,
                "--imgedit-stock-precision",
                "-m",
                "evaluation.imgedit._judge_MLU590",
                "--slow-processor",
            ]
        )
        return
    run(
        [
            container,
            "--imgedit-stock",
            "-c",
            (
                "from pathlib import Path; "
                "from evaluation.imgedit._judge import judge; "
                "from tianyi.platforms.MLU_590.precision import set_precision; "
                'set_precision(); judge(Path("/outputs"))'
            ),
        ]
    )


if __name__ == "__main__":
    main()
