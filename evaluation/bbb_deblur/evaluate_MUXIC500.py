"""Run LTX-2.3 Deblur on the five Big Buck Bunny clips on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.text_benchmark import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["ltx23_deblur"], default="ltx23_deblur")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir or ROOT / "outputs" / args.model / "bbb_muxic500"
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}

    def run_cpu(module):
        subprocess.run(
            [
                ROOT / "scripts/run_muxic500.sh",
                "--cpu",
                "--bash",
                "-c",
                'PATH="/opt/tianyi/ffmpeg44/bin:$PATH" exec python3 -B -m "$1"',
                "bbb-deblur",
                f"evaluation.bbb_deblur.{module}",
            ],
            env=env,
            check=True,
        )

    run_cpu("prepare")
    launcher = ROOT / "tianyi/platforms/MUXI_C500" / args.model / "run.sh"
    for line in (output / "requests.jsonl").read_text().splitlines():
        request = json.loads(line)
        subprocess.run(
            [
                launcher,
                "--guides",
                request["guides"],
                "--prompt",
                request["prompt"],
                "--seed",
                str(request["seed"]),
                "--output",
                request["output"],
            ],
            env=env,
            check=True,
        )
    run_cpu("score")
    metrics = json.loads((output / "metrics.json").read_text())
    for name in ("psnr_db", "ssim"):
        changes = [
            clip["restored"][name] - clip["guide"][name] for clip in metrics["clips"]
        ]
        print(
            f"{name}: {metrics['macro_mean']['restored'][name]:.6f}, "
            f"mean change {sum(changes) / len(changes):+.6f}, "
            f"improved {sum(x > 0 for x in changes)}/{len(changes)}"
        )


if __name__ == "__main__":
    main()
