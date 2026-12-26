"""Measure same-source face reconstruction on 15 AVSpeech test clips."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["v_express"], required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()

    output = (args.output_dir or Path("outputs") / args.model) / "avspeech"
    (output / "videos").mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output.resolve())}
    cpu = [ROOT / "scripts/run_mlu590.sh", "--v-express-cpu", "-m"]
    infer = ROOT / "tianyi/platforms/MLU_590" / args.model / "run.sh"
    subprocess.run([*cpu, "evaluation.avspeech.prepare"], env=env, check=True)
    for index in range(15):
        name = f"AVS{index + 1:02d}"
        case = Path("/outputs/inputs") / name
        subprocess.run(
            [
                infer,
                "--reference",
                case / "reference.jpg",
                "--audio",
                case / "audio_16k_mono.wav",
                "--keypoints",
                case / "kps.pth",
                "--output",
                f"/outputs/videos/{name}.mp4",
                "--seed",
                str(42 + index),
            ],
            env=env,
            check=True,
        )
    subprocess.run([*cpu, "evaluation.avspeech.score"], env=env, check=True)


if __name__ == "__main__":
    main()
