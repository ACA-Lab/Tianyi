"""Generate and score 100 class-conditioned ImageNet samples on MetaX C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "dip_imagenet",
            "facm_stage2",
            "mar_base",
            "pixeldit_xl_imagenet256",
            "rit_xl",
            "sit_redi_xl2",
            "sit_xl_internal_guidance",
            "spectral_forcing_700m",
            "terdit_600m",
        ),
        required=True,
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    output = (
        args.output_dir or ROOT / "outputs" / args.model / "imagenet_class_fid_muxic500"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    model_dir = ROOT / "tianyi/platforms/MUXI_C500" / args.model
    config = ROOT / "tianyi/models" / args.model / "config.json"
    options = json.loads(config.read_text()) if config.is_file() else {}
    batch_size = options.get("imagenet_class_fid", {}).get("batch_size", 32)
    subprocess.run(
        [
            model_dir / "run.sh",
            "--class-labels",
            *(str(label) for label in range(0, 1000, 10)),
            "--seed",
            "42",
            "--output-dir",
            "/outputs/generated",
        ],
        check=True,
        env=env,
    )
    scorer_paths = ["/opt/tianyi/clean-fid", "/opt/tianyi/wam"]
    if args.model != "dip_imagenet":
        scorer_paths.reverse()
    scorer_paths.append("/opt/tianyi/vbench-runtime/lib/python3.10/site-packages")
    env["TIANYI_MUXI_PYTHONPATH"] = ":".join(scorer_paths)
    launcher = ROOT / "scripts/run_muxic500.sh"
    subprocess.run(
        [launcher, "--cpu", "-m", "evaluation.imagenet_class_fid.reference"],
        check=True,
        env=env,
    )
    subprocess.run(
        [
            launcher,
            "--cpu",
            "-m",
            "evaluation.imagenet_class_fid.score",
            "--batch-size",
            str(batch_size),
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
