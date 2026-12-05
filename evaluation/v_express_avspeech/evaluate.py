"""Run the 15-case paired AVSpeech evaluation."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.v_express_avspeech.prepare import FIXTURES, prepare
from evaluation.zip_members import file_hash

ROOT = Path(__file__).resolve().parents[2]


def write_requests(output, use_prepared):
    rows = []
    for row in json.loads(FIXTURES.read_text()):
        sample = row["id"]
        if use_prepared:
            for name, expected in row["prepared_sha256"].items():
                path = output / "processed" / sample / name
                if file_hash(path) != expected:
                    raise ValueError(
                        f"{sample}: {name} differs from the archived input"
                    )
        base = f"/outputs/processed/{sample}"
        rows.append(
            dict(
                image=f"{base}/reference.jpg",
                audio=f"{base}/audio_16k_mono.wav",
                keypoints=f"{base}/kps.pth",
                seed=row["seed"],
                output=f"/outputs/videos/{sample}.mp4",
            )
        )
    (output / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/v_express_avspeech"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument(
        "--use-prepared", action="store_true", help="Use the archived processed inputs"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        prepare(output)
        return
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    launch = ROOT / "scripts/run_a100.sh"
    cpu = [launch, "a100-cu124-v-express-cpu", "python", "-m"]
    if not args.use_prepared:
        subprocess.run(
            [
                *cpu,
                "evaluation.v_express_avspeech.evaluate",
                "--prepare-only",
                "--output-dir",
                "/outputs",
            ],
            env=env,
            check=True,
        )
    write_requests(output, args.use_prepared)
    subprocess.run(
        [
            ROOT / "tianyi/models/v_express/run.sh",
            "--requests",
            "/outputs/requests.jsonl",
        ],
        env=env,
        check=True,
    )
    subprocess.run([*cpu, "evaluation.v_express_avspeech.score"], env=env, check=True)


if __name__ == "__main__":
    main()
