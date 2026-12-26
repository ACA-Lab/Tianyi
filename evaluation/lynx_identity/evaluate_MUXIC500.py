"""Generate and score the frozen Lynx identity subset on MetaX C500."""

import argparse
import os
import subprocess
from pathlib import Path

from evaluation.lynx_identity.evaluate import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/lynx_identity_muxic500")
    )
    args = parser.parse_args()
    devices = os.environ.get("MUXI_RENDER_DEVICES", "").split(",")
    if len(devices) != 2 or not all(devices) or len(set(devices)) != 2:
        parser.error("Set MUXI_RENDER_DEVICES to two distinct C500 render nodes")
    runner = ROOT / "scripts/run_muxic500.sh"
    launcher = ROOT / "tianyi/platforms/MUXI_C500/lynx_full/run.sh"
    env = {
        **os.environ,
        "TIANYI_OUTPUT_DIR": str(args.output_dir.resolve()),
        "TIANYI_MUXI_PYTHONPATH": "/opt/tianyi/lynx/deps",
    }
    subprocess.run(
        [
            runner,
            "--cpu",
            "--bash",
            "-c",
            "HOME=/hf python3 -B -m evaluation.lynx_identity.prepare",
        ],
        env=env,
        check=True,
    )
    single = {**env, "MUXI_RENDER_DEVICE": devices[0]}
    del single["MUXI_RENDER_DEVICES"]
    single.pop("MUXI_SECOND_RENDER_DEVICE", None)
    for label, phase_env in (("single", single), ("dual", env)):
        subprocess.run(
            [launcher, "--requests", f"/outputs/{label}.jsonl"],
            env=phase_env,
            check=True,
        )
    env["TIANYI_MUXI_PYTHONPATH"] = (
        "/opt/tianyi/lynx/deps:/opt/tianyi/lynx:/opt/tianyi/insightface"
    )
    subprocess.run(
        [runner, "--cpu", "-m", "evaluation.lynx_identity.score", "--device", "cpu"],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
