"""Score the FlashPortrait author case 1 on nine VBench dimensions."""

import argparse
import hashlib
import os
import subprocess
from pathlib import Path
from urllib.request import urlopen

from evaluation.flashportrait_vbench.evaluate import CASE, FIXTURES, PROMPT, ROOT

RUNNER = ROOT / "scripts/run_muxic500.sh"


def prepare(output, env):
    for name, expected in FIXTURES.items():
        with urlopen(f"{CASE}/{name}", timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Author fixture differs from the archive: {name}")
        (output / name).write_bytes(data)

    subprocess.run(
        [
            RUNNER,
            "--cpu",
            "--bash",
            "-c",
            'exec /opt/tianyi/ffmpeg44/bin/ffmpeg "$@"',
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            "/outputs/driven_video.mp4",
            "-frames:v",
            "49",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-threads:v",
            "34",
            "-x264-params",
            "lookahead-threads=8",
            "/outputs/driving.mp4",
        ],
        env=env,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/flashportrait/vbench-muxic500")
    )
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output)}
    if not args.score_only:
        prepare(output, env)
        subprocess.run(
            [
                ROOT / "tianyi/platforms/MUXI_C500/flashportrait/run.sh",
                "--reference",
                "/outputs/reference.png",
                "--driving",
                "/outputs/driving.mp4",
                "--prompt",
                PROMPT,
                "--output",
                "/outputs/generated.mp4",
            ],
            env=env,
            check=True,
        )

    subprocess.run(
        [
            RUNNER,
            "--cpu",
            "-m",
            "evaluation.vbench_t2v.score_clip_MUXIC500",
            "--device",
            "cpu",
            "--video",
            "/outputs/generated.mp4",
            "--prompt",
            PROMPT,
            "--expected-frames",
            "48",
            "--exclude-dimension",
            "human_action",
            "--output",
            "/outputs/vbench_metrics.json",
        ],
        env={
            **env,
            "TIANYI_MUXI_OMP_NUM_THREADS": "8",
            "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
        },
        check=True,
    )


if __name__ == "__main__":
    main()
