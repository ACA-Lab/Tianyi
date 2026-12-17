"""Evaluate SCAIL-2 SAT on the 15 X-Dance pairs with VBench-I2V."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_mlu590.sh"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["scail2_sat"], default="scail2_sat")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "outputs/scail2_sat/xdance"
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    card = os.environ.get("MLU_CARDS", "0,1").split(",")[0]
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(output), "MLU_CARD": card}
    subprocess.run(
        [RUN, "--scail2-prepare", "-m", "evaluation.scail2_sat_xdance.prepare"],
        env=env,
        check=True,
    )

    # The reference run sampled case zero alone, then split the rest four ways.
    requests = (output / "requests.jsonl").read_text().splitlines()
    if len(requests) != 15:
        raise ValueError("Expected 15 X-Dance pairs")
    model = ROOT / "tianyi/platforms/MLU_590" / args.model
    batches = [
        requests[:1],
        requests[4::4],
        requests[1::4],
        requests[2::4],
        requests[3::4],
    ]
    for index, batch in enumerate(batches):
        name = f"requests-{index}.jsonl"
        (output / name).write_text("\n".join(batch) + "\n")
        subprocess.run(
            [model / "run.sh", "--requests", f"/outputs/{name}"], env=env, check=True
        )

    subprocess.run(
        [
            RUN,
            "--vbench-i2v-cpu-border",
            "-m",
            "evaluation.vbench_i2v._score_MLU590",
            "--fixtures",
            "/workspace/evaluation/scail2_sat_xdance/fixtures.json",
            "--expected-frames",
            "33",
            "--metric-name",
            "vbench_i2v_xdance_task_matched_proxy_macro_mean_10",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
