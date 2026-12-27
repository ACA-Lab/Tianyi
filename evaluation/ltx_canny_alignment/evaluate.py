"""Generate and score the frozen LTX-2.3 Canny walking clip."""

import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = json.loads(Path(__file__).with_name("fixture.json").read_text())


def main(*, ascend=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/ltx_canny_alignment")
    )
    parser.add_argument("--prediction", type=Path, help="Score an existing MP4.")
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
    cpu.extend(["-m", "evaluation.ltx_canny_alignment._benchmark"])
    subprocess.run([*cpu, "prepare", "/outputs"], env=env, check=True)
    if args.prediction is None:
        subprocess.run(
            [
                models / "ltx23_chinese_drama_canny/run.sh",
                "--guides",
                "/outputs/guides",
                "--prompt",
                FIXTURE["prompt"],
                "--seed",
                str(FIXTURE["seed"]),
                "--output",
                "/outputs/generated.mp4",
            ],
            env=env,
            check=True,
        )
    elif args.prediction.resolve() != output / "generated.mp4":
        shutil.copyfile(args.prediction, output / "generated.mp4")
    subprocess.run([*cpu, "score", "/outputs"], env=env, check=True)


if __name__ == "__main__":
    main()
