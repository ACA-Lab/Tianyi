"""Generate on MetaX C500 and score the 100-video VideoCoF-Bench subset on CPU."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = Path("/opt/tianyi/videocof")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("videocof",))
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/videocof")
    args = parser.parse_args()
    env = os.environ.copy()
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    env["TIANYI_OUTPUT_DIR"] = str(args.output_dir.resolve())
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/videocof/deps:/opt/tianyi/stream-diffvsr/deps:"
        "/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.35:/opt/tianyi/cinescale/deps"
    )
    subprocess.run(
        [
            ROOT / "scripts/run_muxic500.sh",
            "-m",
            "evaluation.videocof.evaluate_MUXIC500",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    if SOURCE.is_dir():
        from evaluation.videocof.evaluate import main as evaluate

        os.environ["VIDEOCOF_SOURCE"] = str(SOURCE)
        evaluate(
            infer_module="tianyi.platforms.MUXI_C500.videocof.infer",
            device="cpu",
            dino_repo="/opt/tianyi/mapanything/dinov2",
            clip_cache="/hf/clip",
        )
    else:
        main()
