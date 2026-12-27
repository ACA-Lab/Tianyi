"""Run LTX-2.3 3DREAL on the 15 frozen Kubric validation clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/kubric_motion_preservation")
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if ascend:
        models = ROOT / "tianyi/platforms/Ascend_910B"
        env["TIANYI_ASCEND_PYTHONPATH"] = "/opt/ComfyUI:/opt/comfy:/opt/wan"
        cpu = ["bash", ROOT / "scripts/run_ascend910b.sh"]
    else:
        models = ROOT / "tianyi/models"
        cpu = [ROOT / "scripts/run_a100.sh", "a100-cu124-py310-cpu", "python"]
    cpu.extend(["-m", "evaluation.kubric_motion_preservation._benchmark"])
    subprocess.run([*cpu, "prepare", "/outputs"], env=env, check=True)
    subprocess.run(
        [
            models / "ltx23_3dreal/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "score", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
