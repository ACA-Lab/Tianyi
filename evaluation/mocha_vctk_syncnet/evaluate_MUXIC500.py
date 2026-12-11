"""Generate and score the 15 VCTK samples on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "scripts/run_muxic500.sh"
MODEL = ROOT / "tianyi/platforms/MUXI_C500/mocha_demo/run.sh"
WORK = "/outputs"
EVALUATOR = "evaluation.mocha_vctk_syncnet.evaluate"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "outputs/mocha")
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.work_dir.resolve())}
    score_env = {
        **env,
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/mochabench-syncnet",
    }
    command = [RUN, "--cpu", "-m", EVALUATOR, "--work-dir", WORK]
    subprocess.run(
        [*command, "--prepare", "--initial-noise-dir", f"{WORK}/noise"],
        env=score_env,
        check=True,
    )
    subprocess.run([MODEL, "--requests", f"{WORK}/requests.jsonl"], env=env, check=True)
    subprocess.run(command, env=score_env, check=True)


if __name__ == "__main__":
    main()
