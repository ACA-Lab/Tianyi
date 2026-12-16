"""Generate and score the 15 Matrix-Game action-control clips on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--work-dir", type=Path, default=ROOT / "outputs/matrix-game-muxic500"
    )
    args = parser.parse_args()
    env = {**os.environ, "TIANYI_OUTPUT_DIR": str(args.work_dir.resolve())}
    env.pop("PYTORCH_ENABLE_SAME_RAND_A100", None)
    source = "/opt/tianyi/matrix-game"
    scorer = f"{source}/GameWorldScore"
    env["TIANYI_MUXI_PYTHONPATH"] = (
        f"{scorer}:{scorer}/GameWorld/third_party/IDM:{source}/deps"
    )
    runner = ROOT / "scripts/run_muxic500.sh"
    evaluation = ["-m", "evaluation.matrix_game_idm.evaluate", "--work-dir", "/outputs"]
    subprocess.run([runner, "--cpu", *evaluation, "--prepare"], env=env, check=True)
    infer = ROOT / "tianyi/platforms/MUXI_C500/matrix_game/run.sh"
    subprocess.run([infer, "--jobs", "/outputs/jobs.json"], env=env, check=True)
    subprocess.run([runner, *evaluation], env=env, check=True)


if __name__ == "__main__":
    main()
