"""Edit the 100 VideoCoF-Bench clips on Ascend 910B and score them on CPU."""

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
    env["TIANYI_OUTPUT_DIR"] = str(args.output_dir.resolve())
    env["TIANYI_ASCEND_PYTHONPATH"] = f"{SOURCE}:/opt/vbench:/opt/wan"
    subprocess.run(
        [
            ROOT / "scripts/run_ascend910b.sh",
            "-m",
            "evaluation.videocof.evaluate_ascend910b",
            "--output-dir",
            "/outputs",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    if SOURCE.is_dir():
        from evaluation.videocof.evaluate import main as evaluate

        os.environ.update(
            VIDEOCOF_SOURCE=str(SOURCE),
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            XFORMERS_DISABLED="1",
            OMP_NUM_THREADS="8",
            OPENBLAS_NUM_THREADS="8",
            MKL_NUM_THREADS="8",
        )
        evaluate(
            infer_module="tianyi.platforms.Ascend_910B.videocof.infer",
            device="cpu",
            dino_repo="/opt/tianyi/mapanything/dinov2",
            clip_cache="/cache/huggingface/clip",
        )
    else:
        main()
