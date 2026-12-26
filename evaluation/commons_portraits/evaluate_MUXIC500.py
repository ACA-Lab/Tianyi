"""Score MetaX C500 reconstructions of the 96 Wikimedia Commons portraits."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        required=True,
        choices=(
            "clearreality_v1",
            "diffbir_v1_general",
            "jasper_flux_upscaler",
            "qai_realesrgan_general_x4v3",
            "ultrasharp",
            "ultrasharp_v2",
        ),
    )
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (
        args.output_dir or ROOT / "outputs" / args.model / "commons-portraits-muxic500"
    )
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    if args.model == "diffbir_v1_general":
        env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/diffbir-v1:/opt/tianyi/diffbir-v1/deps:"
            "/opt/tianyi/lightningdit/deps:/opt/tianyi/qwen-edit-sdpa:"
            "/opt/tianyi/transformers-4.51:/opt/tianyi/modelscope142:/opt/tianyi/hairfastgan/deps"
        )
    elif args.model == "jasper_flux_upscaler":
        env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
        env["TIANYI_MUXI_PYTHONPATH"] = (
            "/opt/tianyi/diffusers-0.35:/opt/tianyi/stream-diffvsr/deps:"
            "/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19:/opt/tianyi/clean-fid"
        )
    else:
        spandrel = "spandrel041" if args.model == "ultrasharp_v2" else "spandrel042"
        env["TIANYI_MUXI_PYTHONPATH"] = (
            f"/opt/tianyi/{spandrel}:/opt/tianyi/hairfastgan/deps"
        )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.commons_portraits.score",
            "--platform",
            "muxic500",
            "--model",
            args.model,
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
