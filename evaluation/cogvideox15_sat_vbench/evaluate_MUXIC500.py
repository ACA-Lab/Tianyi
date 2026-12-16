"""Score the first 16 frames of CogVideoX 1.5 SAT videos on C500."""

import argparse
import json
import os
import subprocess
from pathlib import Path

from evaluation.cogvideox15_sat_vbench.evaluate import ROOT

TRIM = """
mkdir -p /outputs/videos
for video in "$@"; do
    /opt/tianyi/ffmpeg44/bin/ffmpeg -v error -y -i "$video" \\
        -vf trim=start_frame=0:end_frame=16,setpts=PTS-STARTPTS -an \\
        -c:v libx264 -preset veryfast -crf 18 -pix_fmt yuv420p -r 16 \\
        -movflags +faststart "/outputs/videos/${video##*/}"
done
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/cogvideox15_5b_sat/vbench-i2v15-muxic500",
    )
    output = parser.parse_args().output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/vbench-runtime/lib/python3.10/site-packages",
        "TIANYI_MUXI_OMP_NUM_THREADS": "8",
    }
    cpu = [ROOT / "scripts/run_muxic500.sh", "--cpu"]
    subprocess.run([*cpu, "-m", "evaluation.vbench_i2v._dataset"], env=env, check=True)

    requests = output / "requests.jsonl"
    rows = [json.loads(line) for line in requests.read_text().splitlines()]
    for row in rows:
        row["output"] = str(Path("/outputs/native_videos") / Path(row["output"]).name)
    requests.write_text("".join(json.dumps(row) + "\n" for row in rows))
    launcher = ROOT / "tianyi/platforms/MUXI_C500/cogvideox15_5b_sat/run.sh"
    subprocess.run(
        [launcher, "--requests", "/outputs/requests.jsonl"], env=env, check=True
    )

    native = [row["output"] for row in rows]
    subprocess.run([*cpu, "--bash", "-ec", TRIM, "trim", *native], env=env, check=True)
    subprocess.run(
        [
            *cpu,
            "-m",
            "evaluation.vbench_i2v._score_MUXIC500",
            "--device",
            "cpu",
            "--expected-frames",
            "16",
            "--metric-name",
            "vbench_i2v_macro_mean_10_sat_first16_proxy",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
