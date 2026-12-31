"""Score the first 16 frames of CogVideoX 1.5 SAT videos on Ascend 910B."""

import argparse
import json
import os
from pathlib import Path
from subprocess import run

from .evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs/cogvideox15_5b_sat/vbench-i2v15-ascend910b",
    )
    output = parser.parse_args().output_dir.resolve()
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(output),
        "TIANYI_ASCEND_PYTHONPATH": "/opt/vbench:/opt/pixart",
    }
    launcher = ["bash", ROOT / "scripts/run_ascend910b.sh", "-m"]
    run([*launcher, "evaluation.vbench_i2v._dataset"], env=env, check=True)
    requests = output / "requests.jsonl"
    rows = [json.loads(line) for line in requests.read_text().splitlines()]
    for row in rows:
        row["output"] = str(Path("/outputs/native_videos") / Path(row["output"]).name)
    requests.write_text("".join(json.dumps(row) + "\n" for row in rows))

    model = ROOT / "tianyi/platforms/Ascend_910B/cogvideox15_5b_sat/run.sh"
    run([model, "--requests", "/outputs/requests.jsonl"], env=env, check=True)
    run(
        [*launcher, "evaluation.cogvideox15_sat_vbench._clip_ascend910b"],
        env=env,
        check=True,
    )
    run(
        [
            *launcher,
            "evaluation.vbench_i2v._score_ascend910b",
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
